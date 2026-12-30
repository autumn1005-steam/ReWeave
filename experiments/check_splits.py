"""Independent, read-only split audit. Writes only extension/split_audit.csv.

Reconstruct each graph from the original TU text streams as a list of integer
bit masks. No imports from the data preparation, model, or evaluation code.
The graph key reproduces the three unlabeled WL rounds in NetworkX 2.8.8.
Key equality is a conservative exclusion rule, not an isomorphism test.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

from array import array
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "extension" / "domains"
SOURCE = "MSRC_21C"
DOMAINS = ("KKI", "Peking_1", "DBLP_v1", "deezer_ego_nets", "ZINC_test")


def check(ok, where):
    if not ok:
        raise ValueError(f"Split audit failed at {where}")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def vertices(bits):
    while bits:
        one = bits & -bits
        yield one.bit_length() - 1
        bits ^= one


def digest(text):
    return hashlib.blake2b(text.encode("ascii"), digest_size=16).hexdigest()


def key(rows):
    neighbors = [list(vertices(b)) for b in rows]
    labels = [str(len(r)) for r in neighbors]
    histogram = []
    for _ in range(3):
        labels = [digest(labels[v] + "".join(sorted(labels[i] for i in nb)))
                  for v, nb in enumerate(neighbors)]
        histogram.extend(sorted(Counter(labels).items()))
    return f"{len(rows)}:{sum(map(len, neighbors)) // 2}:{digest(str(tuple(histogram)))}"


def read_raw(name):
    archive = ROOT / (name + ".zip")
    with ZipFile(archive) as z:
        def stream(suffix):
            files = [s for s in z.namelist() if s.split("/")[-1] == name + suffix
                     and "__MACOSX" not in s.split("/")]
            check(len(files) == 1, name + suffix)
            return z.open(files[0])

        # Index zero is unused in TU's one-based global vertex space.
        owner, first, orders = array("I", [0]), [], []
        with stream("_graph_indicator.txt") as f:
            for line in f:
                g = int(line) - 1
                if g == len(orders):
                    first.append(len(owner))
                    orders.append(0)
                check(g >= 0 and g == len(orders) - 1, name + " vertex order")
                orders[g] += 1
                owner.append(g)
        check(orders, name + " empty data")
        external = name != SOURCE
        graphs = {g: [0] * n for g, n in enumerate(orders) if not external or 6 <= n <= 60}
        edges = loops = 0
        with stream("_A.txt") as f:
            for line in f:
                x, y = map(int, line.split(b","))
                check(0 < x < len(owner) and 0 < y < len(owner) and owner[x] == owner[y],
                      name + " edge index")
                edges += 1
                g = owner[x]
                if x == y:
                    loops += 1
                elif g in graphs:
                    u, v = x - first[g], y - first[g]
                    graphs[g][u] |= 1 << v
                    graphs[g][v] |= 1 << u
    too_many = [g for g, a in graphs.items() if external and sum(x.bit_count() for x in a) > 300]
    for g in too_many:
        del graphs[g]
    counts = dict(raw=len(orders), nodes=len(owner) - 1, edge_rows=edges,
                  self_loop_rows_removed=loops, below_6_nodes=sum(n < 6 for n in orders),
                  above_60_nodes=sum(n > 60 for n in orders),
                  above_150_edges_after_node_filter=len(too_many), eligible=len(graphs))
    return graphs, counts, sha(archive)


def audit_source():
    graphs, counts, checksum = read_raw(SOURCE)
    n = counts["raw"]
    check(n == len(graphs) == 209, "complete source population")
    source_keys = [key(a) for a in graphs.values()]
    # Stable identifier of the published 209-graph source manifest.
    manifest = "e6cf3e73b1f0ddc9b72de362061fef78d5e8daad8c09df8570def3372349a446"
    for seed in (42, 43, 44):
        ids = list(range(n))
        random.Random(seed).shuffle(ids)
        k, j = 8 * n // 10, 8 * n // 10 + n // 10
        training, val, test = ids[:k], ids[k:j], ids[j:]
        split = canonical(dict(dataset_name=SOURCE, num_graphs=n, seed=seed,
                               train_indices=training, validation_indices=val,
                               test_indices=test, dataset_manifest_hash=manifest))
        for ratio in (10, 25):
            path = ROOT / "panel" / f"{SOURCE}_{ratio}_{seed}" / "ids.json"
            cell = json.loads(path.read_text(encoding="utf-8"))
            sampled = set(random.Random(seed).sample(training, (k * ratio + 99) // 100))
            visible = [i for i in training if i in sampled]
            # Independent MT19937 replay of the CPU integer draws for this panel.
            raw = np.random.RandomState(seed + 509).randint(0, 2**32, 64, dtype="uint32")
            idx = (raw % len(visible)).tolist()
            fields = dict(dataset=SOURCE, seed=seed, ratio=ratio, index_base=0, train=visible,
                          test=test, validation=val, manifest_hash=manifest, split_hash=split,
                          data_sha256=checksum, sample_indices=idx, sample=[visible[i] for i in idx])
            for field, expected in fields.items():
                check(cell[field] == expected, f"{path.parent.name} {field}")
            check({source_keys[i] for i in visible}.isdisjoint(source_keys[i] for i in test),
                  f"{path.parent.name} source train/test key overlap")
    print("Verified all six source manifests and all source topologies", flush=True)
    return set(source_keys), checksum


def audit_arrays(name, graphs, requests, reference):
    checked = 0
    with np.load(SPLITS / (name + ".npz"), allow_pickle=False) as data:
        for ids, matrix, lengths in [(requests, "requests", "n"), (reference, "reference", "nr")]:
            a, ns = data[matrix], data[lengths]
            check(a.dtype == np.bool_ and a.shape == (len(ids), 60, 60), name + " array")
            check(ns.shape == (len(ids),) and ns.dtype.kind in "iu", name + " lengths")
            for j, graph_id in enumerate(ids):
                rows = graphs[graph_id]
                expected = np.zeros((60, 60), dtype=bool)
                for r, bits in enumerate(rows):
                    expected[r, list(vertices(bits))] = True
                check(6 <= ns[j] == len(rows) <= 60 and expected.sum() <= 300
                      and np.array_equal(a[j], expected), f"{name} {matrix}[{j}] id={graph_id}")
                checked += 1
    return checked


def audit_external(index, sources, source_sha, prior):
    name = DOMAINS[index]
    meta_path = SPLITS / (name + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    graphs, counts, checksum = read_raw(name)
    seed = 271828 + index
    fields = dict(name=name, sha256=checksum, seed=seed, source_sha256=source_sha,
                  source_unique_keys=len(sources), networkx="2.8.8",
                  digest="n:m:unlabeled networkx WL, iterations=3, digest_size=16",
                  indexing="zero-based raw graph index",
                  url=f"https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip")
    for field, value in fields.items():
        check(meta[field] == value, f"{name} {field}")
    # Retain the first eligible archive index for each key, in encounter order.
    first = {}
    for i, rows in graphs.items():
        first.setdefault(key(rows), i)
    source_removed = len(sources.intersection(first))
    excluded = {d: 0 for d in DOMAINS[:index]}
    kept = {}
    for k, i in first.items():
        if k in sources:
            continue
        if k in prior:
            excluded[prior[k]] += 1
        else:
            kept[i] = k
    check(meta["exclusions_by_prior_domain"] == excluded, name + " exclusion attribution")
    perm = list(kept)
    rng = random.Random(seed)
    rng.shuffle(perm)
    cut = min(128, len(perm) // 2)
    ref, pool = perm[:cut], perm[cut:]
    req = pool[:64]
    if 0 < len(req) < 64:
        req.extend(rng.choices(pool, k=64 - len(req)))
    for field, ids in (("kept", list(kept)), ("reference", ref), ("request_pool", pool),
                       ("request", req)):
        check(meta[field + "_ids"] == ids, f"{name} {field} indices/order")
        check(meta[field + "_keys"] == [kept[i] for i in ids], f"{name} {field} keys")

    counts.update(within_domain_duplicates=len(graphs) - len(first), unique_eligible=len(first),
                  source_key_exclusions=source_removed, prior_domain_key_exclusions=sum(excluded.values()),
                  all_key_exclusions=len(graphs) - len(kept), retained=len(kept), reference=len(ref),
                  request_pool=len(pool), requests=len(req), unique_requests=len(set(req)),
                  top_up=len(req) - len(set(req)))
    for field, expected in counts.items():
        check(meta["counts"][field] == expected, f"{name} {field}, expected {expected}")
    check(len(set(req)) == min(64, len(pool)) and set(req) <= set(pool), name + " unique requests")
    ks = set(meta["kept_keys"])
    overlap = dict(source_overlap=len(ks.intersection(sources)), prior_overlap=len(ks.intersection(prior)),
                   pool_ref_overlap=len(set(meta["request_pool_keys"]).intersection(meta["reference_keys"])),
                   draw_ref_overlap=len(set(meta["request_keys"]).intersection(meta["reference_keys"])))
    check(not any(overlap.values()) and len(ks) == len(kept), f"{name} overlap {overlap}")
    valid = len(ref) >= 2 and len(req) == 64
    check(meta["status"] == ("ok" if valid else "insufficient data"), name + " status")
    checked = audit_arrays(name, graphs, req, ref) if valid else 0
    prior.update(dict.fromkeys(ks, name))
    print(name, "verified", checked, "arrays,", len(set(req)), "unique requests,", len(ref),
          "references, zero key overlap", flush=True)
    return dict(dataset=name, status=meta["status"], seed=seed, **counts, **overlap,
                arrays_verified=checked, source_keys=len(sources), archive_sha256=checksum,
                source_sha256=source_sha, manifest_sha256=sha(meta_path),
                array_sha256=sha(SPLITS / (name + ".npz")) if valid else "")


def main():
    sources, source_sha = audit_source()
    prior = {}
    rows = [audit_external(i, sources, source_sha, prior) for i in range(len(DOMAINS))]
    path = ROOT / "extension" / "split_audit.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
