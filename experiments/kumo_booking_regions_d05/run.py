"""Test transfer of label-sensitive retrieval to an independent pretrained architecture."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lookahead_boost_d05.coverage import remaining_forests
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "kumo_booking_regions_d05"
REPORT = ROOT / "reports" / OUT.name
SOURCE = ART / "tabicl_label_sensitive_distance_d04"
WEIGHT = "70d6aee8fd13416300afead71a5145a40edb790952e2417d87f27b3f7e57793d"


def scores(tag, ids, y):
    plan = SOURCE / f"{tag}_geometry.npz"
    with np.load(plan) as g:
        q, t, anchor, plans, routes = g["q"], g["train"], g["anchor"], g["supports"], g["assignments"]
    names = ["ordinary", *[f"{arm}_{c}" for arm, regions in enumerate(plans) for c in range(len(regions))]]
    if any(not (OUT / f"{tag}_{name}.npz").exists() for name in names):
        subprocess.run(
            [str(ROOT / ".venv-kumo/bin/python"), "-Bu", str(Path(__file__).with_name("worker.py")), tag],
            check=True,
        )

    def read(name, s, rows):
        with np.load(OUT / f"{tag}_{name}.npz") as z:
            assert z["weights"].item() == WEIGHT and z["plan"].item() == sha256(plan)
            for key, v in (("ids", ids[rows]), ("q", rows), ("train", ids[s]), ("labels", y[s])):
                np.testing.assert_array_equal(z[key], v)
            p = z["p"]
            assert p.shape == (len(rows),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            return p

    local = []
    for arm in (0, 1):
        p = np.full(len(q), np.nan)
        for c, s in enumerate(plans[arm]):
            mask = routes[arm] == c
            assert np.isin(s, t).all()
            p[mask] = read(f"{arm}_{c}", s, q[mask])
        assert np.isfinite(p).all()
        local.append(p)
    return q, read("ordinary", anchor, q), *local


def main():
    ids, y, best, known, later = load_booking_conformity()
    summary, held, old_vote, unresolved = remaining_forests()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    assert summary["remaining"] == 392
    REPORT.mkdir(exist_ok=True)
    n = len(y)
    report = dict(
        reference=59376537,
        weights=WEIGHT,
        source_model="https://huggingface.co/nvidia/Kumo-Tabular",
        folds={},
        method="Use two NVIDIA Kumo Medium views with the same 2,048 training passengers per region as the stored TabICL experiment. Fix the Kumo input table and all outcome labels. Compare a region geometry derived from true-versus-permuted anchor embeddings to the geometry from two permutations, and to a fixed ordinary anchor. Transfer one quarter of the true-regional versus ordinary Kumo log odds. The matched control transfers permuted-regional versus ordinary log odds.",
        gate="Stop after folds 4 and 0 if the transfer and both native comparisons are nonpositive. Export only with positive five-fold accuracy against the incumbent and permuted transfer, positive native accuracy against the ordinary model, and nonnegative late net or three positive folds.",
    )
    oof = np.full((5, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, ordinary, real, null = scores(tag, ids, y)
        score = replay(best[q], ordinary, real, 0.25, 1e-7)
        ctrl = replay(best[q], ordinary, null, 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                ordinary,
                real,
                score,
                report,
                version="rank_first_kumo_booking_regions",
                weight=0.25,
            )
            return
        oof[:, q] = [score, ctrl, ordinary, real, null]
        report["folds"][k] = comparison(y[q], best[q], score)
        m = np.isfinite(oof[0])
        report["all"] = comparison(y[m], best[:n][m], oof[0, m])
        report["control"] = comparison(y[m], oof[1, m], oof[0, m])
        report["native_ordinary"] = comparison(y[m], oof[2, m], oof[3, m])
        report["native_permuted"] = comparison(y[m], oof[4, m], oof[3, m])
        report["later"] = comparison(y[later], best[:n][later], oof[0, later])
        seen = unresolved & m[known]
        miss = old_vote != y[known]
        views = [(v[known] >= 0.5) != old_vote for v in oof[2:]]
        for name, flag in (
            ("any_native", np.logical_or.reduce(views)),
            ("true_only", views[1] & ~views[0] & ~views[2]),
        ):
            report[name] = dict(
                corrected=int((seen & miss & flag).sum()),
                harmed=int((seen & ~miss & flag).sum()),
                in_scope=int((seen & miss).sum()),
            )
        pilot = [report[key]["net"] for key in ("all", "native_ordinary", "native_permuted")]
        stop = k == 0 and max(pilot) <= 0
        if k == 3:
            np.testing.assert_array_equal(known, m)
            stop = min(report[key]["net"] for key in ("all", "control", "native_ordinary")) <= 0 or (
                report["later"]["net"] < 0 and sum(f["net"] > 0 for f in report["folds"].values()) < 3
            )
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, report["status"], pilot, report["control"]["net"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    main()
