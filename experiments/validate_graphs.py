"""Independent structural QA of followup.py's packed *generated* graphs.

Run with --partial while jobs are running. Only a completed JSON record makes
a cell available. The default requires all 72 cells. No evaluation reference
arrays, model loaders or generator code are used. Results go to graph_audit.csv.

The raw adjacency is the baseline for labeled degrees, total triangles and
support. Its upstream degree plan is not part of the archive. Rows of the CSV
describe one generator, training fraction, seed and evaluation domain. Drift
and validity counts are graph counts. Bad selectors count individual choices.
The failed_requests column counts each affected request only once.
"""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


HERE = Path(__file__).resolve().parent
ROOT = HERE / "extension"
SOURCE = "MSRC_21C"
EXTERNAL = ("KKI", "Peking_1", "DBLP_v1", "deezer_ego_nets", "ZINC_test")
KINDS = ("ReWeave", "RNN")
N, WIDTH, TOL = 64, 60, 1e-7
SELECTORS = ("start", "res", "point", "nearest", "joint") + tuple(
    f"uniform{i}" for i in range(10)
)
FIELDS = (
    "kind", "r", "s", "domain", "ok", "peer_checked", "requests", "candidates",
    "graphs", "supported", "positive_supported", "invalid_graphs", "degree_drift",
    "triangle_drift", "component_increase", "pool_participation_drift",
    "pool_component_drift", "duplicate_candidates", "bad_selectors", "mask_drift",
    "allocation_worse", "pool_allocation_drift", "failed_requests",
    "merger_rows", "bad_merger_records", "events", "sha256", "issues",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(maxsize=None)
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(directory, kind, r, s, domain, record, issues):
    source = HERE / "panel" / f"{SOURCE}_{r}_{s}"
    fitted = read(directory / "fitted.json")
    heads = read(directory / "heads.json")
    ids_path = source / "ids.json"
    manifest = read(ids_path)
    generator = source / "ck1500.pt" if kind == "ReWeave" else directory / "generator.pt"
    digest = sha(directory / (domain + ".npz"))
    offset = 231001 if domain == SOURCE else 400000 + 1000 * EXTERNAL.index(domain)
    if (record["kind"], record["r"], record["s"], record["domain"], record["offset"]) != (
        kind, r, s, domain, offset
    ):
        issues.append("cell_metadata")
    if (manifest["dataset"], manifest["ratio"], manifest["seed"]) != (SOURCE, r, s):
        issues.append("training_cell")
    if record["sha256"] != digest:
        issues.append("npz_sha256")
    if not record["generator"] == fitted["checkpoint"] == sha(generator):
        issues.append("generator_sha256")
    if not record["selector"] == heads["checkpoint"] == sha(directory / "selector.pt"):
        issues.append("selector_sha256")
    if heads["start"] != sha(directory / "training.npz"):
        issues.append("training_sha256")
    if fitted["steps"] != 1500 or fitted["ids"] != sha(ids_path):
        issues.append("training_manifest")
    if kind == "ReWeave" and not 0 <= record["max_residual"] <= 0.002:
        issues.append("projection_residual")
    ids = record["ids"]
    if len(ids) != N or any(type(i) is not int for i in ids):
        issues.append("request_ids")
    if domain == SOURCE:
        if not set(ids).issubset(manifest["train"]):
            issues.append("request_outside_training")
    elif ids != read(ROOT / "domains" / (domain + ".json"))["request_ids"]:
        issues.append("external_request_order")
    return digest


def graph_facts(packed, n):
    """Count triangles from common neighbors on actual edges, using integers."""
    length = len(n)
    if packed.shape != (length, WIDTH * WIDTH // 8) or packed.dtype != np.uint8:
        raise ValueError("unexpected packed adjacency shape or dtype")
    a = np.unpackbits(packed, axis=1).view(bool).reshape(length, WIDTH, WIDTH)
    valid_nodes = np.arange(WIDTH) < n[:, None]
    invalid = (
        (a != a.transpose(0, 2, 1)).any(axis=(1, 2))
        | a.diagonal(axis1=1, axis2=2).any(axis=1)
        | (a.any(axis=2) & ~valid_nodes).any(axis=1)
        | (a.any(axis=1) & ~valid_nodes).any(axis=1)
    )
    d = a.sum(axis=2)
    g, u, v = np.nonzero(np.triu(a, 1))
    twice = np.zeros(d.shape, dtype=np.int64)
    for lo in range(0, len(g), 32768):
        j = slice(lo, lo + 32768)
        common = (a[g[j], u[j]] & a[g[j], v[j]]).sum(axis=1)
        np.add.at(twice, (g[j], u[j]), common)
        np.add.at(twice, (g[j], v[j]), common)
    invalid |= (twice % 2 != 0).any(axis=1) | (twice.sum(axis=1) % 6 != 0)
    # One block-diagonal traversal, then discard the isolated padding vertices.
    blocks = coo_matrix(
        (np.ones(len(g), dtype=bool), (g * WIDTH + u, g * WIDTH + v)),
        shape=(length * WIDTH, length * WIDTH),
    ).tocsr()
    labels = connected_components(blocks, directed=False)[1].reshape(length, WIDTH)
    labels[~valid_nodes] = -1
    labels.sort(axis=1)
    q = (np.diff(labels, axis=1) != 0).sum(axis=1) + (n == WIDTH)
    return d, twice // 2, q, invalid


def allocation(d, t, target):
    """Reconstruct the integer-support mask and the mean weighted CDF distance."""
    breaks = np.array([0, 1e-8, .05, .20, .35, .50, .70, .90, 1.000001])
    centers = (breaks[:-1] + breaks[1:]) / 2
    centers[0] = 0
    row, node = np.nonzero(d >= 2)
    deg = d[row, node]
    denom = np.log1p(np.maximum(d.max(axis=1), 2))
    group = np.minimum(3, (4 * np.log1p(deg) / denom[row]).astype(int))
    closure = 2 * t[row, node] / (deg * (deg - 1))
    bins = np.searchsorted(breaks[1:-1], closure, side="left")
    key = (4 * row + group) * 8 + bins
    hist = np.bincount(key, minlength=len(d) * 32).reshape(len(d), 4, 8)
    size = hist.sum(axis=2)
    mask = (size > 0) & (target.sum(axis=2) > 0)
    cdf = (hist / np.maximum(size[:, :, None], 1) - target).cumsum(axis=2)
    distance = (np.abs(cdf[:, :, :-1]) * np.diff(centers)).sum(axis=2)
    # Empty rows are excluded. A zero placeholder for an empty mask is never tested.
    return mask, (distance * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)


def merger_checks(logs, eligible, edge_counts):
    seen = set()
    bad = 0
    for row in logs:
        i, k, count = row["i"], row["k"], row["admissible"]
        if i not in eligible or i in seen:
            bad += 1
            continue
        seen.add(i)
        m = int(edge_counts[i])
        ok = (
            count >= 0 and k == min(8, count)
            and row["h_scans"] == row["uniform_scans"] == k * m * (m - 1)
            and row["h_success"] in (0, 1) and row["uniform_success"] in (0, 1)
            and (k or not (row["h_success"] or row["uniform_success"]))
            and (k < count or row["h_success"] == row["uniform_success"])
        )
        bad += int(not ok)
    return bad + len(eligible - seen)


def audit_arrays(z, record, row, issues):
    n, sizes, requested = z["n"], z["sizes"], z["requested_q"]
    for name, x, low, high in (("n", n, 1, WIDTH), ("sizes", sizes, 1, 32),
                               ("requested_q", requested, 1, n)):
        if x.shape != (N,) or x.dtype.kind not in "iu" or np.any((x < low) | (x > high)):
            raise ValueError(f"invalid {name}")
    n, sizes = n.astype(np.int64), sizes.astype(np.int64)
    target = z["target"].astype(np.float64)
    if target.shape != (N, 4, 8) or not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("invalid target histogram")
    mass = target.sum(axis=2)
    if np.any((mass > 0) & (np.abs(mass - 1) > 1e-6)):
        issues.append("target_mass")

    idx = np.arange(N)
    pool = np.repeat(idx, sizes)
    owners = np.concatenate((idx, idx, idx, pool))
    first = sizes.cumsum() - sizes
    arrays = [z[name] for name in ("raw", "guarded", "repaired", "candidates")]
    for arr, count in zip(arrays, (N, N, N, len(pool))):
        if arr.shape != (count, WIDTH * WIDTH // 8) or arr.dtype != np.uint8:
            raise ValueError("invalid packed matrix count, width or dtype")
    packed = np.concatenate(arrays)
    d, t, q, invalid = graph_facts(packed, n[owners])
    mask, error = allocation(d, t, target[owners])
    support = mask.any(axis=1)
    triangles = t.sum(axis=1) // 3
    candidates = slice(3 * N, None)
    start = 3 * N + first[pool]
    # Guard after raw, repair after guard, then each refined candidate after repair.
    previous = np.concatenate((idx, idx, idx + N, pool + 2 * N))
    failed = np.zeros(N, dtype=bool)

    def count(name, failure, who=owners):
        row[name] = int(failure.sum())
        failed[who[failure]] = True

    count("invalid_graphs", invalid)
    count("degree_drift", (d != d[owners]).any(axis=1))
    count("triangle_drift", triangles != triangles[owners])
    count("mask_drift", (mask != mask[owners]).any(axis=1))
    count("component_increase", q > q[previous])
    count("pool_participation_drift", (t[candidates] != t[start]).any(axis=1), pool)
    count("pool_component_drift", q[candidates] != q[start], pool)
    count("pool_allocation_drift", support[start] & (np.abs(error[candidates] - error[start]) > TOL), pool)
    count("allocation_worse", support[owners] & (
        (error > error[previous] + TOL) | (error > error[owners] + TOL)
    ))

    # Keys are exact labeled adjacency bytes within a request, never graph hashes.
    duplicates = 0
    for i, (begin, size) in enumerate(zip(first, sizes)):
        keys = {a.tobytes() for a in arrays[-1][begin:begin + size]}
        duplicates += int(size) - len(keys)
        if len(keys) != size:
            failed[i] = True
    row["duplicate_candidates"] = duplicates
    row["bad_selectors"] = 0
    for name in SELECTORS:
        choice = z[name] if name in z else None
        if choice is None or choice.shape != (N,) or choice.dtype.kind not in "iu":
            bad = np.ones(N, dtype=bool)
        else:
            bad = (choice < 0) | (choice >= sizes)
            if name == "start":
                bad |= choice != 0
        row["bad_selectors"] += int(bad.sum())
        failed |= bad
    eligible = set(np.flatnonzero((requested == 1) & (q[N:2*N] > 1)))
    bad_log = merger_checks(record["audit"], eligible, d[N:2*N].sum(axis=1) // 2)
    row.update(requests=N, candidates=len(pool), graphs=len(owners),
               supported=int(support[:N].sum()),
               positive_supported=int((support[:N] & (triangles[:N] > 0)).sum()),
               failed_requests=int(failed.sum()), bad_merger_records=bad_log,
               merger_rows=len(record["audit"]), events=len(record["events"]))
    if failed.any():
        issues.append("failed_requests=" + ":".join(map(str, np.flatnonzero(failed))))
    if bad_log:
        issues.append("merger_record")
    # Conditioning controls should be identical across both generators. The same
    # external requests must also recur in the same order across all six source fits.
    return tuple(record["ids"]), n.tobytes(), requested.astype(np.int64).tobytes(), target.tobytes()


def main(partial=False):
    rows, pairs, external = [], {}, {}
    for r in (10, 25):
        for s in (42, 43, 44):
            for domain in (SOURCE,) + EXTERNAL:
                for kind in KINDS:
                    directory = ROOT / kind / f"{r}_{s}"
                    path = directory / (domain + ".json")
                    if partial and not path.is_file():
                        continue
                    issues = []
                    row = dict(kind=kind, r=r, s=s, domain=domain, peer_checked=0, issues=issues)
                    rows.append(row)
                    try:
                        record = read(path)
                        row["sha256"] = metadata(directory, kind, r, s, domain, record, issues)
                        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
                            controls = audit_arrays(z, record, row, issues)
                        pairs.setdefault((r, s, domain), []).append((row, controls))
                        if domain != SOURCE:
                            external.setdefault(domain, []).append((row, controls))
                    except Exception as exc:
                        issues.append(f"{type(exc).__name__}: {exc}")
    for group in pairs.values():
        if len(group) == 2:
            for row, _ in group:
                row["peer_checked"] = 1
                if group[0][1] != group[1][1]:
                    row["issues"].append("paired_ids_or_controls")
        elif not partial:
            group[0][0]["issues"].append("peer_unavailable")
    for group in external.values():
        if any(controls != group[0][1] for _, controls in group):
            for row, _ in group:
                row["issues"].append("external_ids_or_controls")
    dest = ROOT / "graph_audit.csv"
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            row["issues"] = " | ".join(row["issues"])
            row["ok"] = int(not row["issues"])
            writer.writerow(row)
    temp.replace(dest)
    failures = sum(1 - row["ok"] for row in rows)
    print(f"{len(rows)}/72 cells, {sum(r.get('graphs', 0) for r in rows)} graphs, "
          f"{sum(r['peer_checked'] for r in rows)//2}/36 pairs, {failures} failed cells.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="skip cells without a JSON record")
    main(parser.parse_args().partial)
