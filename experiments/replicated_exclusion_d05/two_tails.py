"""Isolate nonlinear information in the other tail of each original within-class spacing rank."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.replicated_exclusion_d05.run import (
    ART,
    PRIOR,
    comparison,
    freeze,
    load_booking_conformity,
    mean_odds,
    rank_features,
    readout,
    replay,
    sha256,
    spacing,
    states,
)

OUT = ART / "two_tailed_booking_ranks_d05"


def estimate(z, roles, q, y, state):
    donor, cal, fit = roles
    rows = np.r_[cal, fit, q]
    s, off = spacing(z, donor, y, rows)
    aa = np.arange(len(cal))
    bb = np.arange(len(cal), len(cal) + len(fit))
    qq = np.arange(len(cal) + len(fit), len(rows))
    native = []
    for c, f in ((aa, bb), (bb, aa)):
        tail = np.r_[f, qq]
        n = len(f)
        args = (y[rows[c]], state[rows[c]], state[rows[tail]])
        upper = rank_features(s[c], s[tail], *args)
        lower = rank_features(-s[c], -s[tail], *args)[:, 1:]
        coef = lstsq(upper[:n], lower[:n], cond=1e-10, lapack_driver="gelsy")[0]
        curved = lower - upper @ coef
        np.testing.assert_allclose(upper[:n].T @ curved[:n], 0, atol=1e-7)
        place = state[rows[f]]
        risk = np.minimum((expit(off[f]) * 5).astype(int), 4)
        keys = np.char.add(np.char.add(place, "/"), risk.astype(str))
        idx = np.arange(n)
        rng = np.random.default_rng(441)
        for key in np.unique(keys):
            selected = np.flatnonzero(keys == key)
            idx[selected] = rng.permutation(selected)
        null = curved.copy()
        null[:n] = curved[idx]
        # Both fits see exactly the same genuine query features.
        pred = [
            readout(a, off[tail], y[rows[f]], n) for a in (upper, np.c_[upper, curved], np.c_[upper, null])
        ]
        native.append(pred)
    return mean_odds(*np.asarray(native))


def forecast(tag, ids, y, state, measure=estimate, out=OUT):
    src = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    pri = PRIOR / f"{tag}.npz"
    index = pd.Index(ids)
    with np.load(src) as z, np.load(pri) as ref:
        t, q = z["train"], z["q"]
        assert ref["geometry"].item() == sha256(src)
        np.testing.assert_array_equal(ref["ids"], ids[q])
        roles = [index.get_indexer(ref[key]) for key in ("donors", "calibration", "readout")]
        allrole = np.concatenate(roles)
        groups = np.asarray([a[:4] for a in ids])
        assert (
            np.isin(allrole, t).all()
            and not np.isin(groups[t], groups[q]).any()
            and len(np.unique(groups[allrole])) == len(allrole)
        )
        rng = np.random.default_rng(90821)
        halves = [np.array_split(rng.permutation(v), 2) for v in roles]
        path = out / f"{tag}.npz"
        if not path.exists():
            coord = np.full((len(ids), z["coords"].shape[1]), np.nan)
            coord[np.r_[t, q]] = z["coords"]
            p = [measure(coord, r, q, y, state) for r in (roles, *zip(*halves, strict=True))]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, q=q, ids=ids[q], source=sha256(src), plan=sha256(pri), pred=p)
            tmp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(q, z["q"])
        np.testing.assert_array_equal(ids[q], z["ids"])
        assert z["source"].item() == sha256(src) and z["plan"].item() == sha256(pri)
        return q, z["pred"]


def main(*, measure=estimate, out=OUT, method=None, version="rank_first_two_tailed_booking_ranks"):
    report_dir = ROOT / "reports" / out.name
    out.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    state = states(ids)
    n = len(y)
    report = dict(
        reference=59376537,
        folds={},
        method=method
        or "For each outcome and its original donor-spacing coordinate, add the inclusive lower-tail log rank from calibration bookings of that same outcome to its existing upper-tail log rank. Remove from both lower-tail features their least-squares projection onto the original readout design using only readout passengers. In the matched control reassign the paired curvature residuals within readout planet/sleep and neighbor-vote quintile while keeping all outer query features genuine. Cross-fit calibration/readout roles and give equal weight to the full-booking estimate and the mean of two complementary half-booking fits on a new split.",
        gate="For exploration require a positive overall transfer and a gain versus shuffled-feature transfer, positive native real versus shuffled accuracy, no late net loss, and positive standalone transfers in both the full-sized and complementary half-sized designs.",
    )
    oof = np.full((7, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        q, ps = forecast("full" if k == "full" else f"fold{k}", ids, y, state, measure, out)
        logits = logit(np.clip(ps, 1e-7, 1 - 1e-7))
        base, real, null = expit(np.average(logits, axis=0, weights=[0.5, 0.25, 0.25]))

        def move(old, new):
            return replay(best[q], old, new, 0.25, 1e-7)

        pred = move(base, real)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["test_changes"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                base,
                real,
                pred,
                report,
                version=version,
                weight=0.25,
            )
            (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        h = expit(logits[1:].mean(0))
        oof[:, q] = [pred, move(base, null), base, real, null, move(ps[0, 0], ps[0, 1]), move(h[0], h[1])]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))

            def cmp(a, b):
                return comparison(y[known], a[known], b[known])

            report["all"] = cmp(best[:n], oof[0])
            report["control"] = cmp(oof[1], oof[0])
            report["native_control"] = cmp(oof[4], oof[3])
            report["native_base"] = cmp(oof[2], oof[3])
            report["full_roles"] = cmp(best[:n], oof[5])
            report["half_roles"] = cmp(best[:n], oof[6])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [
                report[key]["net"] for key in ("all", "control", "native_control", "full_roles", "half_roles")
            ]
            ok = min(gains) > 0 and report["later"]["net"] >= 0
            report["status"] = "eligible" if ok else "retired"
            (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
