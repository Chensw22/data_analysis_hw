"""Replace the incumbent's class-spacing evidence using the contrastive donor metric."""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.run import representatives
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
from scored_context_incumbent import load_label_sensitive

METRIC = ART / "contrastive_booking_metric_d05"
OUT = ART / "contrastive_spacing_ranks_d05"
REPORT = ROOT / "reports" / OUT.name


def forecast(tag, ids, y, state):
    source = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    path = METRIC / f"{tag}_plan.npz"
    if not path.exists():
        subprocess.run(
            [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", str(Path(__file__).with_name("run.py")), tag],
            check=True,
        )
    with np.load(source) as g, np.load(path) as m:
        t, q, anchor, base = g["train"], g["q"], g["anchor"], g["coords"]
        delta = m["coordinates"].astype(float)
        assert m["base"].item() == sha256(source)
        np.testing.assert_array_equal(m["ids"], ids[np.r_[t, q]])
    group = np.asarray([a[:4] for a in ids])
    rng = np.random.default_rng(441)
    donor = representatives(anchor, group, rng)
    others = t[~np.isin(group[t], group[anchor])]
    cal, fit = np.array_split(rng.permutation(representatives(others, group, rng)), 2)
    rng_state = rng.bit_generator.state
    ask = np.r_[cal, fit, q]
    assert not np.isin(group[t], group[q]).any()
    n = len(cal)
    a = np.arange(n)
    b = np.arange(n, n + len(fit))
    end = np.arange(n + len(fit), len(ask))
    scaled = base / np.sqrt(np.mean(np.sum(base[: len(t)] ** 2, axis=1)))
    results = []
    for geom in (base, np.c_[scaled, delta[0]], np.c_[scaled, delta[1]]):
        z = np.full((len(ids), geom.shape[1]), np.nan)
        z[np.r_[t, q]] = geom
        distances, offset = spacing(z, donor, y, ask)
        directions = []
        for c, f, filename in ((a, b, f"{tag}.npz"), (b, a, f"{tag}_reversed.npz")):
            labels = y[ask[c]]
            sham = labels.copy()
            rng.bit_generator.state = rng_state
            for key in np.unique(state[ask[c]]):
                ix = state[ask[c]] == key
                sham[ix] = rng.permutation(labels[ix])
            tail = np.r_[f, end]
            pred = []
            for target in (labels, sham):
                design = rank_features(distances[c], distances[tail], target, state[ask[c]], state[ask[tail]])
                pred.append(readout(design, offset[tail], y[ask[f]], len(f)))
            if not results:
                with np.load(PRIOR / filename) as old:
                    for key, check in (
                        ("donors", ids[donor]),
                        ("calibration", ids[ask[c]]),
                        ("readout", ids[ask[f]]),
                        ("ids", ids[q]),
                    ):
                        np.testing.assert_array_equal(old[key], check)
                    for name, p in zip(("real", "control"), pred, strict=True):
                        np.testing.assert_allclose(old[name], p, rtol=2e-7, atol=1e-8)
                    pred = [old["real"], old["control"]]
            directions.append(pred)
        results.append(mean_odds(*np.asarray(directions)))
    pack = np.array(results)
    np.savez_compressed(OUT / f"{tag}.npz", q=q, ids=ids[q], p=pack, metric=sha256(path))
    return q, pack


def main():
    ids, y, best, known, later = load_booking_conformity()
    previous, truth, earlier, _, _ = load_label_sensitive()
    np.testing.assert_array_equal(ids, previous)
    np.testing.assert_array_equal(y, truth)
    state = states(ids)
    n = len(y)
    report = dict(
        reference=59376537,
        folds={},
        method="Replace only the scored class-calibration evidence. Preserve all original donors, calibrators, readout bookings and within-state label permutations. Append the 32 noise-normalized contrastive coordinates to the native 32-dimensional embedding with equal training-set energy. Compare against geometry built with the rotated noise covariance. Recompute class spacing, neighbor offsets and real and displaced calibration readouts in each geometry, in both role directions. Subtract the original real-minus-displaced log odds and add the new evidence at the original quarter coefficient.",
        gate="Require positive five-fold transfer versus both the official model and the rotated-covariance control, and either a nonnegative later fold or three improving folds.",
    )
    oof = np.full((4, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, ps = forecast(tag, ids, y, state)
        log = logit(np.clip(ps, 1e-7, 1 - 1e-7))
        old, real, null = expit(log[:, 0] - log[:, 1])
        pred = replay(best[q], old, real, 0.25, 1e-7)
        np.testing.assert_allclose(
            best[q], replay(earlier[q], ps[0, 1], ps[0, 0], 0.25, 1e-7), rtol=1e-7, atol=1e-9
        )
        np.testing.assert_allclose(
            pred, replay(earlier[q], ps[1, 1], ps[1, 0], 0.25, 1e-7), rtol=1e-7, atol=1e-9
        )
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                old,
                real,
                pred,
                report,
                version="rank_first_contrastive_spacing_ranks",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, replay(best[q], old, null, 0.25, 1e-7), ps[0, 0], ps[1, 0]]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [report[v]["net"] for v in ("all", "control", "native", "later")]
            ok = min(gains[:2]) > 0 and (
                gains[3] >= 0 or sum(r["net"] > 0 for r in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, flush=True)
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
