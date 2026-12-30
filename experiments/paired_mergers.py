"""Paired, single-round diagnostic on an already guarded adjacency matrix.

Call audit_merger only for a connected request still disconnected after the
ordinary prejoin, DCLR and postjoin passes. No graph is returned or committed.
"""

import networkx as nx
import numpy as np

if __package__:
    from .guard import centers, edges as bin_edges, facts
else:
    from guard import centers, edges as bin_edges, facts


def _crossings(a):
    """Use the edge order, largest-component tie rule and orientation of repair.merge."""
    g = nx.from_numpy_array(a)
    parts = sorted(nx.connected_components(g), key=len)
    if len(parts) <= 1:
        return np.empty((0, 4), dtype=np.intp)
    bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
    inner = [e for e in g.edges if e[0] in parts[-1]]
    outer = [e for e in g.edges if e[0] not in parts[-1]]
    ix, jx = np.nonzero(
        np.array([e not in bridges for e in outer], dtype=bool)[:, None]
        | np.array([e not in bridges for e in inner], dtype=bool)[None, :]
    )
    if not ix.size:
        return np.empty((0, 4), dtype=np.intp)
    return np.column_stack((np.asarray(outer)[ix], np.asarray(inner)[jx]))


def _swap(a, u, v, w, z):
    b = a.copy()
    b[u, v] = b[v, u] = b[w, z] = b[z, w] = False
    b[u, w] = b[w, u] = b[v, z] = b[z, v] = True
    return b


def _allocation(degree, target, mask):
    """Batch form of guard.err on the supplied fixed support."""
    group = np.minimum(3, np.floor(4 * np.log1p(degree) / np.log1p(max(degree.max(), 2))))
    rows = [(np.flatnonzero((group == k) & (degree >= 2)), target[k])
            for k in np.flatnonzero(mask)]
    if any(not len(idx) for idx, _ in rows):
        raise ValueError("Active allocation stratum has no eligible vertices")
    den = np.maximum(degree * (degree - 1), 1)
    weights = np.diff(centers)

    def score(t):
        bins = np.searchsorted(bin_edges[1:-1], 2 * t / den, side="left")
        offset = 8 * np.arange(len(t))[:, None]
        result = np.zeros(len(t))
        for idx, ref in rows:
            codes = (bins[:, idx] + offset).ravel()
            counts = np.bincount(codes, minlength=8 * len(t)).reshape(-1, 8)
            cdf = np.cumsum(counts / len(idx) - ref, axis=1)
            result += np.abs(cdf[:, :-1]) @ weights
        return result / max(len(rows), 1)

    return score


def _updated_counts(b, t, u, v, w, z):
    """Exact per-vertex triangle counts for a batch of valid second switches."""
    out = np.broadcast_to(t, (len(u), len(t))).copy()
    row = np.arange(len(u))
    for i, j in ((u, v), (w, z)):
        lost = b[i] & b[j]
        cnt = lost.sum(axis=1)
        out -= lost
        out[row, i] -= cnt
        out[row, j] -= cnt
    # The added edges are disjoint. Remove the former partners from the
    # common neighbors before counting the triangles on each new edge.
    for i, j, old_i, old_j in ((u, w, v, z), (v, z, u, w)):
        gained = b[i] & b[j]
        gained[row, old_i] = gained[row, old_j] = False
        cnt = gained.sum(axis=1)
        out += gained
        out[row, i] += cnt
        out[row, j] += cnt
    return out


def _scan(b, h, acceptable, score, bound):
    """Scan both orientations of every unordered pair, including invalid slots."""
    edge = np.argwhere(np.triu(b, 1))
    x = b.astype(np.int64)
    common = x @ x
    t = (common * b).sum(1) // 2
    found = h == 0 and acceptable(b)
    scanned = 0
    # Limit pair-array workspace even when many edges are present.
    ids = np.arange(len(edge))
    block = max(1, 65536 // len(edge))
    for lo in range(0, len(edge), block):
        left, right = np.nonzero(ids[lo:lo + block, None] < ids[None, :])
        u, v = edge[lo + left].T
        i, j = edge[right].T
        distinct = (u != i) & (u != j) & (v != i) & (v != j)
        removed = common[u, v] + common[i, j]
        for w, z in ((i, j), (j, i)):
            valid = distinct & ~b[u, w] & ~b[v, z]
            # Each retained diagonal u-z or v-w accounts for one spurious
            # common neighbor at each of the two proposed edges.
            delta = common[u, w] + common[v, z] - removed - 2 * b[u, z] - 2 * b[v, w]
            scanned += delta.size
            if found:
                continue
            matches = np.flatnonzero(valid & (delta == h))
            for start in range(0, len(matches), 256):
                idx = matches[start:start + 256]
                if score is not None:
                    counts = _updated_counts(b, t, u[idx], v[idx], w[idx], z[idx])
                    idx = idx[score(counts) <= bound]
                # Check the actual adjacency of the surviving endpoints.
                if any(acceptable(_swap(b, u[r], v[r], w[r], z[r])) for r in idx):
                    found = True
                    break
    return scanned, found


def audit_merger(a, target, mask, seed):
    """Compare low triangle loss (h) with uniform order on the same input.

    Both orders use the same independent random priorities on admissible
    crossings. Each gets k=min(8, admissible) first switches, each applied to
    the original graph with orientation 1. Every first switch triggers a full
    scan even if an earlier one succeeded. Only endpoint verification may stop
    after a success for that crossing. A success means exactly one fewer
    component, unchanged degrees and triangle total, and no increase in D
    beyond 1e-12 on the fixed mask. Empty support disables the last condition.

    The six integer fields are admissible, k, h_scans, uniform_scans,
    h_success and uniform_success. Scans count oriented second-switch slots
    before validity filtering. Each method scans k*m*(m-1) slots on m edges.
    Success is a 0/1 indicator for finding at least one feasible endpoint.
    """
    d, t, q = facts(a)
    choices = _crossings(a)
    k = min(8, len(choices))
    result = dict(admissible=len(choices), k=k, h_scans=0, uniform_scans=0,
                  h_success=0, uniform_success=0)
    if not k:
        return result
    mask = np.asarray(mask, dtype=bool)
    target = np.asarray(target, dtype=np.float64)
    score = _allocation(d, target, mask) if mask.any() else None
    bound = score(t[None])[0] + 1e-12 if score is not None else None

    def acceptable(y):
        dy, ty, qy = facts(y)
        return (qy == q - 1 and np.array_equal(dy, d) and ty.sum() == t.sum()
                and (score is None or score(ty[None])[0] <= bound))

    x = a.astype(np.int64)
    common = x @ x
    u, v, w, z = choices.T
    loss = common[u, v] + common[w, z]
    priority = np.random.default_rng(seed).random(len(choices))
    orders = (("h", np.lexsort((priority, loss))), ("uniform", np.argsort(priority, kind="stable")))
    m = int(d.sum() // 2)
    for name, order in orders:
        for j in order[:k]:
            b = _swap(a, *choices[j])
            scans, ok = _scan(b, loss[j], acceptable, score, bound)
            result[name + "_scans"] += scans
            result[name + "_success"] |= int(ok)
        if result[name + "_scans"] != k * m * (m - 1):
            raise RuntimeError("Incomplete second-switch scan")
    return result
