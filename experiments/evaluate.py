"""Validate and evaluate ReWeave outputs on their held-out reference graphs.

From experiments/, pass one or more files produced by run_reweave.py.
Without arguments, evaluate the original 30 settings in generated/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from panel import cells, extra, folder, manifest, sets, sha
from guard import facts
from metrics import hists, kern, score, summarize, within
from run_reweave import corpus, metadata


def evaluate(path):
    """Return unscaled, clipped MMD and structural diagnostics for one 64-graph draw."""
    with np.load(path, allow_pickle=False) as saved:
        dataset, ratio, seed = cell = tuple(json.loads(str(saved["cell"])))
        if dataset not in sets + extra:
            raise ValueError(f"Unknown collection: {dataset}")
        offset = int(saved["offset"])
        external = dataset in extra
        source = ("MSRC_21C", ratio, seed) if external else cell
        ids = folder(source) / "ids.json"
        assert str(saved["manifest"]) == sha(ids)
        assert json.loads(ids.read_text()) == manifest(*source)
        raw = corpus(dataset)
        m = metadata(cell) if external else json.loads(ids.read_text())
        indices = saved["sample_indices"]
        assert indices.shape == (64,) and (indices >= 0).all()
        if external:
            assert offset == 0 and indices.tolist() == m["sample"]
            requests = indices.tolist()
        else:
            if not offset:
                assert indices.tolist() == m["sample_indices"]
            requests = [m["train"][i] for i in indices]

        subset = "validation" if offset else "test"
        assert set(requests) <= set(m["train"])
        assert not set(m["train"]).intersection(m[subset])
        reference = [raw[i] for i in m[subset]]
        assert len(reference) >= 2

        final, initial = saved["adj"], saved["initial"]
        assert final.shape == initial.shape == (64, 186, 186)
        assert final.dtype == initial.dtype == np.bool_
        assert saved["details"].shape[0] == 64
        graphs = []
        connected = 0
        for i, j in enumerate(requests):
            n = len(raw[j])
            assert saved["details"][i, 0] == n
            for a in (initial[i], final[i]):
                assert not a[n:, :].any() and not a[:, n:].any()
            g = final[i, :n, :n]
            d0, t0, q0 = facts(initial[i, :n, :n])
            d, t, q = facts(g)
            assert np.array_equal(d, d0) and t.sum() == t0.sum() and q <= q0
            connected += int(q == 1)
            graphs.append(g)

    primary = [score(x, y, bw) for x, y, bw in zip(hists(reference), hists(graphs), [1, 0.1, 1])]
    independent = [
        np.sqrt(max(0, within(x) + within(y) - 2 * kern(x, y).mean()))
        for x, y in zip(summarize(reference), summarize(graphs))
    ]
    assert np.allclose(primary, independent, rtol=0, atol=1e-7)
    return dict(
        dataset=dataset, ratio=ratio, seed=seed, offset=offset, reference=subset,
        graphs=len(graphs), connected=connected, degree=float(primary[0]),
        clustering=float(primary[1]), spectral=float(primary[2]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Evaluation requires Python assertions.")
    paths = args.files or [Path("generated") / (folder(c).name + ".npz") for c in cells]
    with threadpool_limits(limits=1):
        for path in paths:
            print(json.dumps(evaluate(path), allow_nan=False))
