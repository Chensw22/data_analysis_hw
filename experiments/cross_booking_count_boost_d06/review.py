"""Recompute transfer hard decisions and list losses independently from frozen fold packets."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.cross_booking_count_boost_d06.run import ARMS, REPORT, OUT, make_lists


def subset_loss(score, y):
    k = int(y.sum())
    coeff = np.full(k+1,-np.inf)
    coeff[0] = 0.
    for v in score:
        coeff[1:] = np.logaddexp(coeff[1:], coeff[:-1]+v)
    return coeff[k] - y@score


def main():
    r = json.loads((REPORT/"results.json").read_text())
    ids,y,members,known,late = load_members()
    review = {}
    for scope, prefix in (("historical","fold"), ("repartitioned","alt")):
        role = r[scope]
        sums = np.zeros(4)
        totals = np.zeros((4,2), int)
        ngroups = 0
        for k in range(5):
            tag = f"{prefix}{k}"
            t,q = get_rows(tag)
            p = OUT / f"{tag}.npz"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == role["folds"][tag]["sha256"]
            with np.load(p) as z:
                fit, cal = z["fit"], z["cal"]
                verify = np.r_[cal, q]
                raw, pars = z["raw"], z["params"]
                risk = z["risk_ask"]
                np.testing.assert_array_equal(ids[verify], z["ids"])
                np.testing.assert_array_equal(np.sort(np.r_[fit,cal]),t)
                assert not (set(ids[fit].astype("U4")) & set(ids[cal].astype("U4")) or
                            set(ids[t].astype("U4")) & set(ids[q].astype("U4")))
                z0 = np.log(risk/(1-risk))
                rebuilt = []
                for u, c in zip(raw,pars,strict=True):
                    pred = z0 + u + c[4] + c[5]*(z0-c[0])/c[2] + c[6]*(u-c[1])/c[3]
                    rebuilt.append(pred)
                np.testing.assert_allclose(rebuilt,z["calibrated"],atol=5e-14)
                u = np.array(rebuilt)[:,len(cal):]
            ref = references(tag,ids,y,members.mean(0))["scored" if prefix=="fold" else "four_model"]
            # Independent decision from directly multiplying reference odds by a fourth root.
            updates = (ref/(1-ref))[None,:] * np.power(np.exp(u-u[0]), .25) >= 1.
            old = (ref>=.5)==y[q]
            good = updates==y[q]
            totals[:,0] += np.sum(good & ~old[None,:],axis=1)
            totals[:,1] += np.sum(~good & old[None,:],axis=1)
            lists = make_lists(np.arange(len(q)), risk[len(cal):], ids[q].astype("U4"))
            for ix in lists:
                yy=y[q[ix]]
                if 0<yy.sum()<len(yy):
                    ngroups += 1
                    sums += [subset_loss(v[ix], yy) for v in u]
        saved = np.array([role["held_nll_per_informative_list"][a] for a in ARMS])
        np.testing.assert_allclose(sums/ngroups,saved,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(totals, np.array([[role["overall"][a]["transfer"][m] for m in ("fixed","harmed")] for a in ARMS]))
        review[scope] = {"queried_informative_lists":ngroups, "max_abs_held_nll_difference":float(np.max(np.abs(sums/ngroups-saved))),
                         "repaired_and_harmed":dict(zip(ARMS,totals.tolist()))}
    (REPORT/"review.json").write_text(json.dumps(review,indent=2)+"\n")


if __name__=="__main__":
    main()
