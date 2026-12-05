"""Check capacity, labels and matched controls before scoring the regional predictors."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.independent_booking_partition_d05.compare import compare
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "regional_query_assignment_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, ids, y, t, q):
    alt = tag.startswith("alt")
    src = (
        ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        if alt
        else ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    )
    with np.load(src) as ref, np.load(OUT / f"{tag}.npz") as z:
        for k, val in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("routes", ref["route" if alt else "parent"]),
        ):
            np.testing.assert_array_equal(z[k], val)
        proto = sha256(REPORT / "protocol.json")
        source = sha256(src)
        assert z["protocol"].item() == proto and z["source"].item() == source
        p, base, route = z["p"], z["base"], z["routes"]
        if alt:
            np.testing.assert_array_equal(base, ref["regional"])
    for c in np.unique(route):
        m = route == c
        with np.load(OUT / f"{tag}_region{c}.npz") as z:
            slots, pool, col, sham = z["slots"], z["pool"], z["col"], z["sham"]
            np.testing.assert_array_equal(z["q"], q[m])
            np.testing.assert_array_equal(z["ids"], ids[q[m]])
            np.testing.assert_array_equal(z["p"], p[:, m])
            np.testing.assert_array_equal(z["subsets"], np.sort([pool[col], pool[sham]], axis=1))
            np.testing.assert_array_equal(z["labels"], y[z["subsets"]])
            assert z["protocol"].item() == proto and z["source"].item() == source
            assert (
                np.isin(pool, t).all()
                and len(np.unique(pool)) == 4096
                and len(np.unique(col)) == len(np.unique(sham)) == 2048
            )
            bins = 2 * (np.arange(4096) * 20 // 4096) + y[pool].astype(int)
            np.testing.assert_array_equal(bins[col], bins[sham])
            u, n = np.unique(slots, return_counts=True)
            assert len(slots) == 2048 and np.isin(u, q[m]).all() and n.max() - n.min() <= 1
            if len(q[m]) <= 2048:
                np.testing.assert_array_equal(u, np.sort(q[m]))
            assert z["cost"].item() <= z["null_cost"].item() + 1e-8
    return base[None], p[None]


def main():
    ids, y, parent, known, later = load_booking_conformity()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"))
    hist = compare(ids, y, parent, known, later, read, ("assignment",))
    r, n = hist["overall"]["assignment"].values()
    report["historical"] = hist
    report["repeat"] = bool(
        r["transfer"]["net"] > max(0, n["transfer"]["net"])
        and r["native"]["net"] > 0
        and hist["later"]["assignment"]["real"]["transfer"]["net"] >= 0
    )
    report["eligible"] = False
    if all((OUT / f"alt{k}.npz").exists() for k in range(5)):
        alt = compare(ids, y, parent, known, later, read, ("assignment",), True)
        report["repartitioned"] = alt
        v, w = alt["overall"]["assignment"].values()
        report["eligible"] = bool(report["repeat"] and v["transfer"]["net"] > max(0, w["transfer"]["net"]))
    if report["eligible"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        lo, hi = read("full", ids, y, np.arange(len(y)), q)
        new = replay(parent[q], lo[0], hi[0, 0], 0.25, 1e-7)
        report["changed"] = int(((new >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            lo[0],
            hi[0, 0],
            new,
            report,
            version="rank_first_regional_query_assignment",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        r["transfer"]["net"], n["transfer"]["net"], r["native"]["net"], report["repeat"], report["eligible"]
    )


if __name__ == "__main__":
    main()
