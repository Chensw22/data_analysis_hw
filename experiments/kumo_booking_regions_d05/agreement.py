"""Test cross-architecture confirmation of the label intervention on identical supports."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.kumo_booking_regions_d05.run import (
    OUT,
    REPORT,
    SOURCE,
    comparison,
    freeze,
    load_booking_conformity,
    replay,
    scores,
)


def tabicl(tag, ids, y, q):
    with np.load(SOURCE / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        supports, routes = z["supports"], z["assignments"]
    out = np.full((2, len(q)), np.nan)
    for arm, name in enumerate(("true", "permuted")):
        for c, s in enumerate(supports[arm]):
            use = routes[arm] == c
            path = SOURCE / f"{tag}_{name}{c}.npz"
            # The historical test arm computed only the true geometry.
            if not path.exists():
                import subprocess

                assert tag == "full" and arm == 1
                local = OUT / f"{tag}_tabicl_control{c}.npz"
                if not local.exists():
                    subprocess.run(
                        [
                            str(ROOT / ".venv-tabpfn/bin/python"),
                            "-Bu",
                            str(Path(__file__).with_name("tabicl_control.py")),
                            tag,
                            str(c),
                        ],
                        check=True,
                    )
                path = local
            with np.load(path) as z:
                for key, v in (("ids", ids[q[use]]), ("training", ids[s]), ("labels", y[s])):
                    np.testing.assert_array_equal(z[key], v)
                out[arm, use] = z["p"]
    assert np.isfinite(out).all()
    return out


def odds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def main():
    info = json.loads((REPORT / "results.json").read_text())
    if len(info["folds"]) != 5:
        return
    ids, y, best, known, later = load_booking_conformity()
    n = len(y)
    f = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(f.PassengerId, ids)
    state = f.HomePlanet.fillna("?").astype(str) + "/" + f.CryoSleep.fillna("?").astype(str)
    report = dict(
        reference=59376537,
        folds={},
        method="Both Kumo and TabICL predict the same queries using the same real and permuted representation-based supports. For Kumo retain the true-minus-permuted log odds only where TabICL gives the change the same sign. Transfer one quarter of this Kumo contrast. Controls use all Kumo changes or permute the TabICL change within each outer fold's planet, sleep state and fixed incumbent-probability decile.",
        gate="Require positive five-fold gain against the incumbent and displaced confirmation; nonnegative versus the unrestricted Kumo contrast and nonnegative later fold or three improving folds.",
    )
    oof = np.full((3, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, _, real, null = scores(tag, ids, y)
        ar, an = tabicl(tag, ids, y, q)
        kd = odds(real) - odds(null)
        td = odds(ar) - odds(an)
        keys = (
            state.iloc[q] + "/" + pd.Series(np.minimum((best[q] * 10).astype(int), 9), index=q).astype(str)
        ).to_numpy(str)
        assert len(keys) == len(q)
        sham = td.copy()
        rng = np.random.default_rng(441)
        for cell in np.unique(keys):
            row = np.flatnonzero(keys == cell)
            sham[row] = rng.permutation(td[row])
        middle = np.full(len(q), 0.5)
        delta = np.where(kd * td > 0, kd, 0.0)
        score = replay(best[q], middle, expit(delta), 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["test_changes"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                middle,
                expit(delta),
                score,
                report,
                version="rank_first_kumo_confirmed_booking_geometry",
                weight=0.25,
            )
            return
        oof[:, q] = [
            score,
            replay(best[q], middle, expit(kd), 0.25, 1e-7),
            replay(best[q], middle, expit(np.where(kd * sham > 0, kd, 0)), 0.25, 1e-7),
        ]
        report["folds"][k] = comparison(y[q], best[q], score)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["unrestricted"] = comparison(y[known], oof[1, known], oof[0, known])
            report["permuted"] = comparison(y[known], oof[2, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            ok = (
                min(report[s]["net"] for s in ("all", "permuted")) > 0
                and report["unrestricted"]["net"] >= 0
                and (report["later"]["net"] >= 0 or sum(r["net"] > 0 for r in report["folds"].values()) >= 3)
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                [report[s]["net"] for s in ("all", "permuted", "unrestricted", "later")],
                flush=True,
            )
            if not ok:
                return


if __name__ == "__main__":
    main()
