"""Estimate uncertainty-specific latent classes and decode the binary passenger outcome."""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05.evaluate import average
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "risk_subclasses_d05"
REPORT = ROOT / "reports" / OUT.name


def metadata(tag, ids, t, q):
    from experiments.lookahead_boost_d05.residual import teacher_offset

    scores = teacher_offset(tag, t, q, ids)
    nt = len(t)
    sign = scores >= 0
    cut = np.array([np.median(np.abs(scores[:nt][sign[:nt] == v])) for v in (False, True)])
    flag = np.abs(scores) <= cut[sign.astype(int)]
    shuffled = flag.copy()
    for rows in (np.arange(nt), np.arange(nt, len(scores))):
        rng = np.random.default_rng(441)
        for v in (False, True):
            part = rows[sign[rows] == v]
            shuffled[part] = flag[rng.permutation(part)]
    path = OUT / f"{tag}_flags.npz"
    np.savez_compressed(
        path, t=t, q=q, training=ids[t], ids=ids[q], cut=cut, flags=np.stack([flag, shuffled])
    )


def forecast(tag, ids, y, t, q):
    metadata(tag, ids, t, q)
    subprocess.run(
        [str(ROOT / ".venv-tabpfn/bin/python"), str(Path(__file__).with_name("worker.py")), tag], check=True
    )
    path = ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz"
    with np.load(path) as z:
        np.testing.assert_array_equal(z["query"], q)
        direct = z["p"]
    with np.load(ART / "tabicl_row_representation_d03" / f"{tag}_geometry.npz") as z:
        s = z["anchor"]
        np.testing.assert_array_equal(z["train"], t)
    result = []
    with np.load(OUT / f"{tag}_flags.npz") as f:
        for arm, flag in enumerate(f["flags"]):
            with np.load(OUT / f"{tag}_{arm}.npz") as z:
                for key, v in (
                    ("training", ids[s]),
                    ("targets", 2 * y[s].astype(int) + flag[np.searchsorted(t, s)]),
                    ("q", q),
                    ("ids", ids[q]),
                    ("query_flag", flag[len(t) :]),
                ):
                    np.testing.assert_array_equal(z[key], v)
                assert z["source"].item() == sha256(OUT / f"{tag}_flags.npz")
                raw = z["joint"].reshape(-1, 2, 2)
                np.testing.assert_allclose(raw.sum((1, 2)), 1, atol=1e-5)
                j = flag[len(t) :].astype(int)
                margin = raw[:, 1].sum(1)
                conditional = raw[np.arange(len(q)), 1, j] / raw.sum(1)[np.arange(len(q)), j]
                result.append([average(margin, conditional), margin, conditional])
    return direct, np.asarray(result)


def main():
    OUT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    raw = np.full((2, 3, len(y)), np.nan)
    scores = raw.copy()
    direct = np.full(len(y), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        d, p = forecast(f"fold{k}", ids, y, t, q)
        raw[:, :, q] = p
        direct[q] = d
        scores[:, :, q] = replay(best[q], d, p, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, 0, q])
        print(k, report["folds"][str(k)]["net"], flush=True)
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 3, 1)))
    from experiments.receipt_exception_d05.coverage import remaining

    _, held, vote, eligible = remaining()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    heads = {}
    for i, name in enumerate(("real", "permuted")):
        for j, kind in enumerate(("mean", "marginal", "conditional")):
            p = raw[i, j, known]
            dissent = (p >= 0.5) != vote
            wrong = y[known] != vote
            heads[name + "_" + kind] = dict(
                native=comparison(y[known], direct[known], p),
                transfer=comparison(y[known], best[: len(y)][known], scores[i, j, known]),
                panel=dict(
                    fixed=int((dissent & eligible & wrong).sum()),
                    harmed=int((dissent & eligible & ~wrong).sum()),
                ),
            )
    net = heads["real_mean"]["transfer"]["net"]
    report.update(
        heads=heads,
        full_fit=net > 0
        and net >= heads["permuted_mean"]["transfer"]["net"]
        and report["folds"]["4"]["net"] >= -1,
    )
    if report["full_fit"]:
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        d, p = forecast("full", ids, y, t, q)
        final = replay(best[q], d, p[0, 0], 0.25, 1e-7)
        report["test_changes"] = int(((best[q] >= 0.5) != (final >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            d,
            p[0, 0],
            final,
            report,
            version="rank_first_tabicl_risk_subclasses",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["transfer"]["net"] for k, v in heads.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
