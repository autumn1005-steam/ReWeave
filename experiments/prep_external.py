"""Build the five external topology splits from TU archives. Place MSRC_21C.zip here first."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

import networkx as nx
import numpy as np
import requests


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "extension" / "domains"
DOMAINS = ("KKI", "Peking_1", "DBLP_v1", "deezer_ego_nets", "ZINC_test")
SOURCE = "MSRC_21C"
ROOT = "https://www.chrsmrrs.com/graphkerneldatasets/"
BASE_SEED = 271828
MAX_N = 60
N_DRAW = 64


def url(name):
    return ROOT + name + ".zip"


def members(z, name):
    out = []
    for suffix in ("_graph_indicator.txt", "_A.txt"):
        files = [x for x in z.namelist() if Path(x).name == name + suffix
                 and "__MACOSX" not in x.split("/")]
        if len(files) != 1:
            raise ValueError(f"{name}: expected one {suffix} file, found {files}")
        out.append(files[0])
    return out


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name):
    archive = HERE / (name + ".zip")
    if archive.exists():
        with ZipFile(archive) as z:
            members(z, name)
        return archive
    if name == SOURCE:
        raise FileNotFoundError(archive)
    tmp = archive.with_suffix(".zip.download")
    print("Retrieving", url(name), flush=True)
    for attempt in range(3):
        try:
            with requests.get(url(name), timeout=(20, 90), stream=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as dest:
                    for chunk in r.iter_content(1024 * 1024):
                        dest.write(chunk)
            with ZipFile(tmp) as z:
                members(z, name)
            tmp.replace(archive)
            print(name, archive.stat().st_size, "bytes", flush=True)
            return archive
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            print("Retrying", name, repr(e), flush=True)
            time.sleep(2 * (attempt + 1))


def topology(path, name):
    """Read only membership and edges. Treat one-based TU indices as zero-based."""
    with ZipFile(path) as z:
        indicator, adjacency = members(z, name)
        membership = np.fromstring(z.read(indicator), sep=" ", dtype=np.int32) - 1
        if (membership.size == 0 or membership[0] != 0 or
                np.any(np.diff(membership) < 0) or np.any(np.diff(membership) > 1)):
            raise ValueError(f"{name}: unexpected graph indicator sequence")
        orders = np.bincount(membership)
        starts = np.cumsum(orders, dtype=np.int64) - orders
        stride = int(orders.max()) if name == SOURCE else MAX_N
        block = stride * stride
        eligible = np.ones(len(orders), dtype=bool)
        if name != SOURCE:
            eligible = (orders >= 6) & (orders <= MAX_N)
        edge_chunks = []
        rows = loops = 0
        with z.open(adjacency) as f:
            while True:
                data = f.read(2**20)
                if not data:
                    break
                data += f.readline()
                if data.count(b",") != len(data.splitlines()):
                    raise ValueError(f"{name}: unexpected edge format")
                arr = np.fromstring(data.replace(b",", b" "), sep=" ", dtype=np.int32)
                if arr.size != 2 * data.count(b","):
                    raise ValueError(f"{name}: incomplete edges")
                if arr.min() < 1 or arr.max() > membership.size:
                    raise ValueError(f"{name}: invalid vertex index")
                u, v = (arr.reshape(-1, 2) - 1).T
                src = membership[u]
                if np.any(src != membership[v]):
                    raise ValueError(f"{name}: edge crosses graph memberships")
                rows += len(u)
                loops += int(np.count_nonzero(u == v))
                good = (u != v) & eligible[src]
                g = src[good].astype(np.int64)
                x, y = u[good] - starts[g], v[good] - starts[g]
                encoded = g * block + np.minimum(x, y) * stride + np.maximum(x, y)
                edge_chunks.append(np.unique(encoded))
    edges = np.unique(np.concatenate(edge_chunks)) if edge_chunks else np.empty(0, dtype=np.int64)
    limits = np.searchsorted(edges, np.arange(len(orders)+1, dtype=np.int64) * block)
    sizes = np.diff(limits)
    if name != SOURCE:
        eligible &= sizes <= 150
    counts = {
        "raw": len(orders), "nodes": len(membership), "edge_rows": rows,
        "self_loop_rows_removed": loops,
        "below_6_nodes": int(np.sum(orders < 6)) if name != SOURCE else 0,
        "above_60_nodes": int(np.sum(orders > MAX_N)) if name != SOURCE else 0,
        "above_150_edges_after_node_filter": int(np.sum(sizes > 150)) if name != SOURCE else 0,
        "eligible": int(np.count_nonzero(eligible))
    }
    def graph(i):
        pairs = edges[limits[i]:limits[i+1]] % block
        n = int(orders[i])
        a = np.zeros((n, n), dtype=bool)
        x, y = pairs // stride, pairs % stride
        a[x, y] = a[y, x] = True
        return a
    return counts, np.flatnonzero(eligible).tolist(), graph


def wl_key(a):
    g = nx.from_numpy_array(a)
    return f"{len(a)}:{g.number_of_edges()}:{nx.weisfeiler_lehman_graph_hash(g, iterations=3)}"


def group_arrays(ids, graph):
    arr = np.zeros((len(ids), MAX_N, MAX_N), dtype=bool)
    ns = np.empty(len(ids), dtype=np.int64)
    for k, i in enumerate(ids):
        a = graph(i)
        n = len(a)
        ns[k] = n
        arr[k, :n, :n] = a
    return arr, ns


def verify(name, protected):
    meta = json.loads((OUTPUT / (name + ".json")).read_text(encoding="utf8"))
    if checksum(HERE / (name + ".zip")) != meta["sha256"]:
        raise ValueError("SHA256 mismatch")
    assert len(set(meta["kept_keys"])) == len(meta["kept_keys"])
    assert set(meta["kept_keys"]).isdisjoint(protected)
    assert set(meta["reference_ids"]).isdisjoint(meta["request_pool_ids"])
    assert set(meta["reference_keys"]).isdisjoint(meta["request_pool_keys"])
    assert set(meta["request_ids"]) <= set(meta["request_pool_ids"])
    assert sorted(meta["reference_ids"] + meta["request_pool_ids"]) == meta["kept_ids"]
    assert len(set(meta["request_ids"])) == min(N_DRAW, len(meta["request_pool_ids"]))
    with np.load(OUTPUT / (name + ".npz"), allow_pickle=False) as saved:
        for group, array, sizes in [("request", "requests", "n"), ("reference", "reference", "nr")]:
            keys = meta[group + "_keys"]
            mats, n = saved[array], saved[sizes]
            assert mats.dtype == np.bool_ and mats.shape == (len(keys), 60, 60)
            assert n.shape == (len(keys),) and np.all((6 <= n) & (n <= 60))
            assert np.all(mats == mats.transpose(0, 2, 1)) and not mats.diagonal(axis1=1, axis2=2).any()
            for a, k, key in zip(mats, n, keys):
                assert not a[k:].any() and a.sum() <= 300 and wl_key(a[:k,:k]) == key


def prepare(index, source_keys, source_sha, earlier):
    name = DOMAINS[index]
    path = fetch(name)
    counts, eligible, graph = topology(path, name)
    kept = []
    seen = {}
    prior_removed = Counter({x:0 for x in DOMAINS[:index]})
    dup = source_removed = 0
    print("Hashing", name, counts, flush=True)
    for i in eligible:
        key = wl_key(graph(i))
        if key in seen:
            dup += 1
            continue
        seen[key] = i
        if key in source_keys:
            source_removed += 1
            continue
        if key in earlier:
            prior_removed[earlier[key]] += 1
            continue
        kept.append(i)
    key_for = {idx: key for key, idx in seen.items()}
    seed = BASE_SEED + index
    rng = random.Random(seed)
    ids = kept.copy()
    rng.shuffle(ids)
    ref_size = min(128, len(ids) // 2)
    ref = ids[:ref_size]
    pool = ids[ref_size:]
    req = pool[:N_DRAW]
    if len(req) < N_DRAW and pool:
        req += rng.choices(pool, k=N_DRAW-len(req))
    counts.update({
        "within_domain_duplicates": dup, "unique_eligible": len(seen),
        "source_key_exclusions": source_removed, "prior_domain_key_exclusions": sum(prior_removed.values()),
        "all_key_exclusions": len(eligible)-len(kept),
        "retained": len(kept), "reference": len(ref), "request_pool": len(pool),
        "requests": len(req), "unique_requests": len(set(req)), "top_up": len(req)-len(set(req))
    })
    assert counts["raw"] == (counts["below_6_nodes"] + counts["above_60_nodes"] +
                             counts["above_150_edges_after_node_filter"] + len(eligible))
    assert len(kept) + dup + source_removed + sum(prior_removed.values()) == len(eligible)
    info = {"name": name, "url": url(name), "sha256": checksum(path), "source_sha256": source_sha,
            "source_unique_keys": len(source_keys), "seed": seed, "networkx": nx.__version__,
            "digest": "n:m:unlabeled networkx WL, iterations=3, digest_size=16",
            "indexing": "zero-based raw graph index", "counts": counts,
            "exclusions_by_prior_domain": dict(prior_removed),
            "status": "ok" if len(ref) >= 2 and len(req) == N_DRAW else "insufficient data"}
    for group, values in (("kept", kept), ("reference", ref), ("request_pool", pool), ("request", req)):
        info[group + "_ids"] = values
        info[group + "_keys"] = [key_for[i] for i in values]
    (OUTPUT / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    if info["status"] == "ok":
        a, n = group_arrays(req, graph)
        b, nr = group_arrays(ref, graph)
        np.savez_compressed(OUTPUT / (name + ".npz"), requests=a, n=n, reference=b, nr=nr)
        verify(name, source_keys.union(earlier))
    earlier.update({key_for[i]:name for i in kept})
    print(name, info["status"], counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if args.fetch_only:
        for name in DOMAINS:
            fetch(name)
        return
    if not __debug__ or nx.__version__ != "2.8.8":
        raise RuntimeError("Use NetworkX 2.8.8 with assertions enabled")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = fetch(SOURCE)
    counts, ids, graph = topology(path, SOURCE)
    source_keys = {wl_key(graph(i)) for i in ids}
    source_sha = checksum(path)
    print(SOURCE, counts, "unique keys", len(source_keys), flush=True)
    prior = {}
    for i, _ in enumerate(DOMAINS):
        prepare(i, source_keys, source_sha, prior)


if __name__ == "__main__":
    main()
