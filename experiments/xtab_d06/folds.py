"""Fit and save both unchanged pilot arms on the entire archived 2048-row supports."""
import sys
from pathlib import Path

from run import OUT, REPORT, ROOT, encode, fit_predict, load_manifest
import hashlib
import json
import resource
from time import perf_counter

import numpy as np
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(tags):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, groups, ids = load_manifest()
    releases = {name:torch.load(OUT / f"{name}.ckpt", map_location="cpu", weights_only=True)["state_dict"]
                for name in ("iter_0", "iter_2k")}
    for tag in tags:
        if tag not in ("fold0", "fold1", "fold2", "fold3", "fold4", "full"):
            raise ValueError(tag)
        source = ROOT / f"artifacts/tabicl_cluster_context_d02/{tag}_ordinary.npz"
        signature = {p.name:digest(p) for p in [source, REPORT/"full_protocol.json", REPORT/"source.json",
                                                Path(__file__), Path(__file__).with_name("run.py")]}
        with np.load(source) as z:
            s, q, tabicl = z["support"], z["ask"], z["p"]
            np.testing.assert_array_equal(ids[s], z["support_ids"])
            np.testing.assert_array_equal(y[s], z["support_labels"])
            np.testing.assert_array_equal(ids[q], z["query_ids"])
        assert len(set(s)) == 2048
        assert not np.intersect1d(groups[s], groups[q]).size if tag != "full" else np.all(q >= len(y))
        dest, summary = OUT / f"{tag}.npz", REPORT / f"{tag}.json"
        if dest.exists() and summary.exists() and json.loads(summary.read_text())["signature"] == signature:
            with np.load(dest) as z:
                np.testing.assert_array_equal(z["signature"], json.dumps(signature, sort_keys=True))
                np.testing.assert_array_equal(q, z["query"])
                np.testing.assert_array_equal(s, z["support"])
            continue
        data, sizes = encode(x, s)
        p, checks, timings = {}, {}, {}
        for name, weights in releases.items():
            start = perf_counter()
            p[name], checks[name] = fit_predict(weights, data, sizes, s, y[s], q)
            timings[name] = perf_counter()-start
        temp = dest.with_suffix(".partial.npz")
        np.savez_compressed(temp, support=s, query=q, support_ids=ids[s], query_ids=ids[q],
                            support_labels=y[s], tabicl=tabicl, signature=json.dumps(signature, sort_keys=True), **p)
        temp.replace(dest)
        result = dict(signature=signature, support_rows=len(s), query_rows=len(q), support_bookings=len(np.unique(groups[s])),
                      query_bookings=len(np.unique(groups[q])), support_query_shared_bookings=len(set(groups[s]) & set(groups[q])),
                      reorder_max_abs=checks, seconds=timings,
                      peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024))
        summary.write_text(json.dumps(result, indent=2)+"\n")
        print(tag, result["seconds"], result["peak_rss_mib"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["fold4", "fold0", "fold1", "fold2", "fold3"])
