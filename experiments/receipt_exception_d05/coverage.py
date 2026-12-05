"""Track actual dissent on previously unanimous held passengers, with each head's coverage."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.contrastive_booking_metric_d05.coverage import remaining as prior_panel
from experiments.receipt_exception_d05.evaluate import OUT, REPORT, average
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    previous, held, vote, available = prior_panel()
    ids, y, _, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    wrong = vote != y[known]
    assert int((wrong & available).sum()) == previous["remaining"]
    idx = pd.Index(held)
    heads = {}

    def add(key, pos, score):
        bank = heads.setdefault(key, np.full(len(held), np.nan))
        assert np.isfinite(score).all() and np.isnan(bank[pos]).all()
        bank[pos] = score

    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as d:
        f = d["folds"][0, : len(y)]
    for k in range(5):
        q = np.flatnonzero(known & (f == k))
        pos = idx.get_indexer(ids[q])
        assert min(pos) >= 0
        for family, columns in (
            ("tree", ("direct", "receipt", "sleep", "separate")),
            ("conditional", ("conditional", "shared", "permuted")),
            ("services", ("direct", "matched", "cycled")),
        ):
            with np.load(OUT / f"fold{k}_{family}.npz") as z:
                np.testing.assert_array_equal(z["ids"], held[pos])
                for key in columns:
                    add(f"{family}_{key}", pos, z[key])
        if k in (4, 0):
            for gate in ("receipt", "sleep"):
                with np.load(OUT / f"fold{k}_tabicl_{gate}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], held[pos])
                    a, b = z["ordinary_new"], z["regional_new"]
                    add(f"tabicl_{gate}_ordinary", pos, a)
                    add(f"tabicl_{gate}_regional", pos, b)
                    add(f"tabicl_{gate}_average", pos, average(a, b))

    def counts(m):
        return dict(fixed=int((m & available & wrong).sum()), harmed=int((m & available & ~wrong).sum()))

    dissent = {k: np.isfinite(p) & ((p >= 0.5) != vote) for k, p in heads.items()}
    any_vote = np.logical_or.reduce(list(dissent.values()))
    main = {
        "conditional_tree": dissent["conditional_conditional"],
        "service_tree": dissent["services_matched"],
        "context_classifier": dissent["tabicl_receipt_average"],
    }
    report = dict(
        prior_errors=previous["remaining"],
        prior_correct=int((available & ~wrong).sum()),
        any_native=counts(any_vote),
        primary_union=counts(np.logical_or.reduce(list(main.values()))),
        primary_two_or_more=counts(np.sum(list(main.values()), axis=0) >= 2),
        remaining=int((available & wrong & ~any_vote).sum()),
        heads={
            key: dict(evaluated=int(np.isfinite(p).sum()), **counts(dissent[key])) for key, p in heads.items()
        },
        scope="Each correct or incorrect historical vote is counted once in the union. Context classifiers cover folds 4 and 0 only. Related tree heads and controls share observations.",
    )
    return report, held, vote, available & ~any_vote


if __name__ == "__main__":
    summary, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["any_native"], summary["primary_union"], summary["remaining"])
