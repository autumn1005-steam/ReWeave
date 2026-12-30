"""ReWeave: Redistributing Triangles for Constrained Graph Generation with Improved Connectivity.

Run this example from the repository root. With Python 3.10 and CPU PyTorch
installed, use the same interpreter for both commands.

    python -m pip install -r experiments/requirements.txt
    python example.py

No data or checkpoints are needed. This example starts after graph realization.
It calls the same compensated merger, verifier and candidate walk as the model.
The example stops before training and spectral selection.

For the learned pipeline, place the original TUDataset MSRC_21C.zip archive
in experiments/ and run these commands in a clean working copy.

    cd experiments
    python panel.py MSRC_21C
    python train.py --cell MSRC_21C 10 42
    python run_reweave.py MSRC_21C 10 42 generated/example.npz --audit
    python evaluate.py generated/example.npz

This trains a 1,500-update generator at 10% access and seed 42. The initial
inference run also trains the residual selector. Leave assertions enabled.
Use a fresh output path for each run.

To run the matched study, use the same experiments directory and run
prep_external.py, panel.py MSRC_21C and check_splits.py first. For each
fraction (10, 25) and seed (42, 43, 44), substitute the corresponding
arguments in these commands.

    python train.py --cell MSRC_21C 10 42
    python fit_control.py 42 --ratio 10
    python followup.py ReWeave 10 42
    python followup.py RNN 10 42

After all six fits per model, run validate_graphs.py, audit_weights.py,
score_runs.py and aggregate.py in that order. For the core regression
suite, install pytest and run python -m pytest core/tests from the root.
"""
from pathlib import Path
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))

import ranking
import repair
from guard import State, facts


def main():
    # A vertex in either component has degree three. Every edge in K4
    # participates in two triangles. K3,3 has no triangles.
    graph = nx.disjoint_union(nx.complete_graph(4), nx.complete_bipartite_graph(3, 3))
    a = nx.to_numpy_array(graph, dtype=bool)
    degree, triangles, components = facts(a)

    # Ask for clustering coefficients near 1/3 in the only occupied stratum.
    target = np.zeros((4, 8), dtype=float)
    target[3, 4] = 1.0
    state = State(a, degree, target)
    if not np.array_equal(repair.join(a), a):
        raise RuntimeError("A triangle-neutral crossing was not expected.")

    def compensate(current):
        endpoint, merges, _ = repair.merge(current, target, state.mask)
        if merges != 1:
            raise RuntimeError("Expected one compensated merger.")
        return endpoint

    if not state.commit("merge", compensate):
        raise RuntimeError(state.events[-1])
    b = state.graph
    after_degree, after_triangles, after_components = facts(b)
    if not (np.array_equal(after_degree, degree) and after_components == 1
            and after_triangles.sum() == triangles.sum() == 12
            and state.error < state.initial):
        raise RuntimeError("Unexpected endpoint.")

    candidates = ranking.pool(b, np.random.default_rng(42))
    for candidate in candidates:
        state.check(b, candidate, "ranking")
    print(f"Components       {components} -> {after_components}")
    print(f"Triangles        {triangles.sum() // 3} -> {after_triangles.sum() // 3}")
    print(f"Allocation error {state.initial:.3f} -> {state.error:.3f}")
    print(f"Verified candidates: {len(candidates)}")


if __name__ == "__main__":
    main()
