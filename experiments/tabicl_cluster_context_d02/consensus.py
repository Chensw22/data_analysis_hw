"""Compare the agreeing part of frozen Causilo and TabICL retrieval log-odds changes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load_cluster

ART = ROOT / "artifacts"
TAB = ART / "tabicl_cluster_context_d02"
CAUSILO = ART / "causilo_cluster_context_d02"
REPORT = ROOT / "reports/tabicl_cluster_context_d02"
CLIP = 1.e-7
WEIGHT = .5


def replay(parent, c_native, c_local, t_native, t_local):
    def odds(p):
        return logit(np.asarray(p, dtype=float).clip(CLIP, 1.-CLIP))
    dc = odds(c_local) - odds(c_native)
    dt = odds(t_local) - odds(t_native)
    agree = np.sign(dc) == np.sign(dt)
    shared = np.where(agree, np.sign(dc) * np.minimum(abs(dc), abs(dt)), 0.)
    result = parent.copy()
    valid = np.isfinite(dc) & np.isfinite(dt) & np.isfinite(parent)
    use = valid & (shared != 0)
    result[use] = expit(odds(parent[use]) + WEIGHT * shared[use])
    result[~valid] = np.nan
    return result, valid & agree, shared


def count(y, parent, result, mask):
    b = (parent[mask] >= .5) == y[mask]
    a = (result[mask] >= .5) == y[mask]
    fixed, damaged = int(np.sum(a & ~b)), int(np.sum(b & ~a))
    return dict(rows=len(a), correct_before=int(b.sum()), correct_after=int(a.sum()),
                fixed=fixed, damaged=damaged, net=fixed-damaged)


def evaluate():
    ids, y, full_parent, known, later = load_cluster()
    n = len(y)
    parent = full_parent[:n]
    with np.load(CAUSILO / "aligned.npz") as c, np.load(TAB / "aligned.npz") as t:
        for z in (c,t):
            np.testing.assert_array_equal(z["ids"], ids[:n])
            np.testing.assert_array_equal(z["evaluated"], known)
            np.testing.assert_array_equal(z["y"], y)
        np.testing.assert_array_equal(t["leader"], parent)
        cn, cl = c["original"], c["conditioned"]
        tn, tl = t["scores"].T
    result, agree, shared = replay(parent, cn, cl, tn, tl)
    np.testing.assert_array_equal(np.isfinite(result), known)
    controls = {"all": known, "early": known & ~later, "later": later}
    for k in range(5):
        with np.load(TAB / f"fold{k}_ordinary.npz") as z:
            mask = np.zeros(n, dtype=bool)
            mask[z["ask"]] = True
            np.testing.assert_array_equal(ids[:n][mask], z["query_ids"])
        controls[f"fold{k}"] = mask
    results = {name: count(y, parent, result, mask) | {"agree": int(np.sum(agree & mask))}
               for name, mask in controls.items()}
    assert sum(results[f"fold{k}"]["rows"] for k in range(5)) == int(known.sum())
    eligible = results["all"]["net"] > 0 and results["later"]["net"] >= 0
    report = dict(reference="59258194", weight=WEIGHT, clip=CLIP,
                  rule="Same signed retrieval log-odds shift in both models contributes the smaller absolute shift; disagreements contribute zero.",
                  full_fit_gate="Positive net on all five folds and nonnegative net on the later holdout.",
                  eligible_for_full_fit=eligible, results=results)
    np.savez_compressed(TAB / "consensus_aligned.npz", ids=ids[:n], y=y, known=known, later=later, parent=parent,
                        causilo_native=cn, causilo_local=cl, tabicl_native=tn, tabicl_local=tl,
                        agree=agree, shared=shared, result=result)
    (REPORT / "consensus.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    evaluate()
