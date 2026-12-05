"""Measure decoded votes against the official incumbent and its remaining unanimous panel."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.contrastive_booking_metric_d05.coverage import remaining
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_exception_d05"
REPORT = ROOT / "reports" / OUT.name
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def average(first, second):
    return expit((logit(np.clip(first, 1e-7, 1 - 1e-7)) + logit(np.clip(second, 1e-7, 1 - 1e-7))) / 2)


def packet(tag, family, ids, t, q):
    def read(name):
        with np.load(OUT / f"{tag}_{name}.npz") as z:
            for key, a in (("ids", ids[q]), ("q", q), ("train", ids[t])):
                np.testing.assert_array_equal(z[key], a)
            return {k: z[k] for k in z.files if k not in {"ids", "q", "train", "source"}}

    if family == "tree":
        p = read(family)
        return p.pop("direct"), p
    receipt, sleep = (read(family + "_" + gate) for gate in ("receipt", "sleep"))
    for k in ("ordinary", "regional"):
        np.testing.assert_array_equal(receipt[k], sleep[k])
    base = average(receipt["ordinary"], receipt["regional"])
    heads = {
        key: average(z["ordinary_new"], z["regional_new"])
        for key, z in (("receipt", receipt), ("sleep", sleep))
    }
    heads.update(receipt_ordinary=receipt["ordinary_new"], receipt_regional=receipt["regional_new"])
    return base, heads


def audit(ids, y, best, known):
    panel, held, vote, available = remaining()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    wrong = available & (y[known] != vote)
    assert wrong.sum() == panel["remaining"]
    x = pd.read_csv(ROOT / "data/official/train.csv")
    np.testing.assert_array_equal(x.PassengerId, ids[: len(y)])
    x = x.loc[known].reset_index(drop=True)
    count = (x[FEES].to_numpy() > 0).sum(axis=1)
    confidence = np.where(vote, best[: len(y)][known], 1 - best[: len(y)][known])
    desc = {}
    for pred in (False, True):
        m = wrong & (vote == pred)
        desc[str(pred)] = dict(
            passengers=int(m.sum()),
            positive_charges=np.bincount(count[m], minlength=6).tolist(),
            cryosleep=x.CryoSleep[m].astype("string").fillna("missing").value_counts().to_dict(),
        )
    (REPORT / "unanimous_panel.json").write_text(
        json.dumps(
            dict(
                source=sha256(ROOT / "reports/contrastive_booking_metric_d05/coverage.json"),
                eligible_errors=int(wrong.sum()),
                eligible_correct=int((available & ~wrong).sum()),
                by_old_vote=desc,
                incumbent_confidence_for_old_vote=dict(
                    zip(
                        ("minimum", "median", "third_quartile", "maximum"),
                        np.quantile(confidence[wrong], [0, 0.5, 0.75, 1]),
                    )
                ),
                note="Positive fees are observed charges strictly above zero; missing charges are retained as unobserved.",
            ),
            indent=2,
        )
        + "\n"
    )
    votes = np.zeros(len(y), bool)
    eligible = np.zeros(len(y), bool)
    votes[known], eligible[known] = vote, available
    return votes, eligible


def run(family, tags):
    ids, y, best, known, _ = load_booking_conformity()
    votes, eligible = audit(ids, y, best, known)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        fold, reserved = design["folds"][0, : len(y)], design["reserved"][: len(y)]
    results = {}
    forecasts = []
    for tag in tags:
        k = int(tag.removeprefix("fold"))
        t = np.flatnonzero(~reserved & (fold != k))
        q = np.flatnonzero(known & (fold == k))
        base, heads = packet(tag, family, ids, t, q)
        forecasts.append((q, base, heads))
        results[tag] = comparison(y[q], best[q], replay(best[q], base, heads["receipt"], 0.25, 1e-7))
    q = np.concatenate([r[0] for r in forecasts])
    assert len(np.unique(q)) == len(q)
    base = np.concatenate([r[1] for r in forecasts])
    candidate_heads = {}
    for key in forecasts[0][2]:
        new = np.concatenate([r[2][key] for r in forecasts])
        m = eligible[q] & ((new >= 0.5) != votes[q])
        row = dict(
            native=comparison(y[q], base, new),
            panel=dict(fixed=int((m & (votes[q] != y[q])).sum()), harmed=int((m & (votes[q] == y[q])).sum())),
        )
        if key in ("receipt", "sleep", "separate"):
            row["transfer"] = comparison(y[q], best[q], replay(best[q], base, new, 0.25, 1e-7))
        candidate_heads[key] = row
    primary = candidate_heads["receipt"]
    complete = len(q) == known.sum()
    if complete:
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / "protocol.json"),
        folds=results,
        panel_denominators=dict(
            wrong=int((eligible[q] & (votes[q] != y[q])).sum()),
            correct=int((eligible[q] & (votes[q] == y[q])).sum()),
        ),
        heads=candidate_heads,
        extend=primary["transfer"]["net"] > 0
        or (primary["transfer"]["net"] == 0 and primary["native"]["net"] > 0),
        full_fit=bool(complete and primary["transfer"]["net"] > 0 and results["fold4"]["net"] >= 0),
    )
    if (
        report["full_fit"]
        and (OUT / ("full_tree.npz" if family == "tree" else "full_tabicl_sleep.npz")).exists()
    ):
        t, full = np.arange(len(y)), np.arange(len(y), len(ids))
        old, heads = packet("full", family, ids, t, full)
        new = heads["receipt"]
        pred = replay(best[full], old, new, 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (best[full] >= 0.5)).sum())
        freeze(
            ids[full],
            best[full],
            old,
            new,
            pred,
            report,
            version="rank_first_receipt_exception_" + family,
            weight=0.25,
        )
    (REPORT / f"{family}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        family,
        {
            k: (v["native"]["net"], v.get("transfer", {}).get("net"), v["panel"])
            for k, v in candidate_heads.items()
        },
        report["extend"],
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
