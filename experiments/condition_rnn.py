"""CPU GraphRNN-S conditioned on the same topology summaries as ReWeave.

fit(train, seed) uses only visible training graphs. draw(state, graphs, seed)
accepts conditioning graphs in request order and returns (adjs, probs).
Each entry is an unpadded NumPy array in generation order. Probabilities are
conditional on the sampled prefix, before any subsequent structural repair.
"""

from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
import torch.nn.functional as F

# Use exactly the plan and closure implementations imported by run_reweave.py.
_SRC = str(Path(__file__).resolve().parents[1] / "core" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from topogenfound.reweave.trainer import (
    batch_distributional_local_closure_controls,
    batch_local_closure_controls,
    compute_topology_plan_v4,
    distributional_local_closure_control_from_adjacency,
    local_closure_control_from_adjacency,
    target_transitivity_from_plan,
)


_WIDTH = 59                    # All predecessors for graph orders 2 through 60.
_COND = 1 + 21 + 4 + 4 + 32 + 1
_STEPS, _BATCH, _LR = 1500, 8, 1e-3


@contextmanager
def _cpu(seed):
    """Keep model initialization reproducible without advancing the caller's RNG."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            with torch.device("cpu"):
                yield
    finally:
        if threads != 1:
            torch.set_num_threads(threads)


class _Rows(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(_WIDTH, 64), nn.ReLU())
        self.gru = nn.GRU(64 + _COND, 128, 2, batch_first=True)
        self.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, _WIDTH))

    def forward(self, x, controls, h=None):
        context = controls[:, None, :].expand(-1, x.size(1), -1)
        rows = torch.cat((self.encoder(x), context), dim=-1)
        y, h = self.gru(rows, h)
        return self.out(y), h


def _conditions(graphs):
    inputs = []
    for i, a in enumerate(graphs):
        if not isinstance(a, np.ndarray) or a.dtype != np.bool_ or a.ndim != 2:
            raise TypeError(f"graph {i} must be a two-dimensional NumPy bool array")
        n = len(a)
        if a.shape != (n, n) or not 2 <= n <= _WIDTH + 1:
            raise ValueError(f"graph {i} must be square with 2 to {_WIDTH + 1} vertices")
        if a.diagonal().any() or not np.array_equal(a, a.T):
            raise ValueError(f"graph {i} must be simple and undirected")
        inputs.append(torch.from_numpy(a.astype(np.float32, order="C")))
    sizes = torch.tensor([len(a) for a in inputs], dtype=torch.long)
    s = torch.stack([compute_topology_plan_v4(a).values[0] for a in inputs]).float()
    target = target_transitivity_from_plan(s)
    local = batch_local_closure_controls(
        [local_closure_control_from_adjacency(a) for a in inputs],
        target_transitivity=target, dtype=s.dtype, device="cpu",
    )
    dist = batch_distributional_local_closure_controls(
        [distributional_local_closure_control_from_adjacency(a) for a in inputs],
        dtype=s.dtype, device="cpu",
    )
    if not torch.equal(local.active_mask, dist.active_mask):
        raise ValueError("Local and distributional controls have different source support")
    # Stratum means can be reconstructed from the residuals and T*. Both
    # controls use the same degree strata, so their mask is included once.
    features = torch.cat((
        sizes[:, None].float(), s, local.residuals, local.active_mask.float(),
        dist.target_histogram.flatten(1), target[:, None],
    ), dim=1)
    if features.shape != (len(inputs), _COND) or not torch.isfinite(features).all():
        raise ValueError("Invalid conditioning features")
    return sizes, features


def _bfs(a, rng):
    """Re-permute each training draw and restart BFS on unvisited components."""
    n = len(a)
    permutation = rng.permutation(n)
    a = a[np.ix_(permutation, permutation)]
    seen = np.zeros(n, dtype=bool)
    order = []
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        queue = [root]
        for u in queue:
            new = np.flatnonzero(a[u] & ~seen)
            seen[new] = True
            queue.extend(new)
        order.extend(queue)
    return a[np.ix_(order, order)]


@torch.inference_mode(False)
@torch.enable_grad()
def fit(train, seed):
    """Fit one cell. The returned dictionary can be saved with torch.save."""
    train = list(train)
    if not train:
        raise ValueError("The visible training set is empty")
    seed = int(seed)
    with _cpu(seed):
        start = time.perf_counter()
        sizes, raw = _conditions(train)
        mean = raw.double().mean(0).float()
        scale = raw.double().std(0, unbiased=False).float()
        scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
        features = (raw - mean) / scale
        net = _Rows().float().train()
        optimizer = torch.optim.Adam(net.parameters(), lr=_LR, foreach=True)
        rng = np.random.default_rng(seed + 2251)
        batches = rng.integers(len(train), size=(_STEPS, _BATCH), dtype=np.int64)
        trace = torch.empty(_STEPS, dtype=torch.float32)
        row, col = np.tril_indices(_WIDTH + 1, -1)
        t = torch.arange(_WIDTH)
        triangle = t[None, :] <= t[:, None]
        for step, ids in enumerate(batches):
            idx = torch.from_numpy(ids)
            lengths = sizes[idx] - 1
            # Trim time positions padded in every graph. The row width stays fixed.
            steps = int(lengths.max())
            y = np.zeros((_BATCH, steps, _WIDTH), dtype=np.float32)
            for j, k in enumerate(ids):
                a = _bfs(train[k], rng)
                count = len(a) * (len(a) - 1) // 2
                u, v = row[:count], col[:count]
                y[j, u - 1, u - 1 - v] = a[u, v]
            y = torch.from_numpy(y)
            valid = triangle[None, :steps, :] & (t[None, :steps, None] < lengths[:, None, None])
            x = torch.cat((torch.ones_like(y[:, :1]), y[:, :-1]), dim=1)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = net(x, features[idx])
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = (bce * valid).sum() / valid.sum()
            loss.backward()
            optimizer.step()
            trace[step] = loss.detach()

        counts = {int(v["step"]) for v in optimizer.state.values()}
        if counts != {_STEPS} or len(optimizer.state) != len(list(net.parameters())):
            raise AssertionError("Incomplete Adam updates")
        if not torch.isfinite(trace).all() or not all(torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError("Nonfinite training state")
        return dict(
            net=net.state_dict(), optimizer=optimizer.state_dict(), steps=_STEPS,
            optimizer_step=counts.pop(), trace=trace, batches=torch.from_numpy(batches),
            mean=mean, scale=scale, width=_WIDTH, condition_dim=_COND, seed=seed,
            batch_size=_BATCH, learning_rate=_LR, train_time=time.perf_counter() - start,
        )


@torch.inference_mode()
def draw(state, graphs, seed):
    """Sample one graph per request using only its size and structural controls."""
    graphs = list(graphs)
    if not graphs:
        return [], []
    if (state["width"], state["condition_dim"]) != (_WIDTH, _COND):
        raise ValueError("Incompatible GraphRNN-S checkpoint")
    with _cpu(seed):
        sizes, raw = _conditions(graphs)
        features = (raw - state["mean"].cpu()) / state["scale"].cpu()
        net = _Rows().float()
        net.load_state_dict(state["net"])
        net.eval()
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        count, n = len(graphs), int(sizes.max())
        x = torch.ones((count, 1, _WIDTH), dtype=torch.float32)
        adj = torch.zeros((count, n, n), dtype=torch.bool)
        prob = torch.zeros((count, n, n), dtype=torch.float32)
        h = None
        for v in range(1, n):
            logits, h = net(x, features, h)
            p = logits[:, 0, :v].sigmoid() * (sizes > v)[:, None]
            bits = torch.bernoulli(p, generator=generator)
            # The RNN emits predecessors v-1,...,0, in reverse traversal order.
            adj[:, v, :v] = bits.flip(1).bool()
            prob[:, v, :v] = p.flip(1)
            x = F.pad(bits, (0, _WIDTH - v))[:, None, :]
        adj = (adj | adj.transpose(1, 2)).numpy()
        prob = (prob + prob.transpose(1, 2)).numpy()
        return (
            [a[:k, :k].copy() for a, k in zip(adj, sizes.tolist())],
            [p[:k, :k].astype(float) for p, k in zip(prob, sizes.tolist())],
        )
