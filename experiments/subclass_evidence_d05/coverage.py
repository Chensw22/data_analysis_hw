"""Audit the observed native votes among previously unanimous held-booking predictions."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_chain_d05.coverage import remaining as prior
from experiments.difficulty_neighbors_d05.evaluate import read as neighbors
from experiments.regional_difficulty_d05.evaluate import forecast as regional
from experiments.subclass_evidence_d05.readout import OUT, REPORT
from experiments.subclass_evidence_d05.replicate import ARMS, variants
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prev, held, vote, eligible = prior()
    ids, y, _, known, _ = load_booking_conformity()
    truth = y[known]
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    assert ((truth != vote) & eligible).sum() == prev["remaining"]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds = z["folds"][0, : len(y)]
    bank = {}
    for k in range(5):
        tag = f"fold{k}"
        q = np.flatnonzero(known & (folds == k))
        pos = np.searchsorted(np.flatnonzero(known), q)

        def add(name, vector):
            arr = bank.setdefault(name, np.full(len(held), np.nan))
            assert np.isnan(arr[pos]).all() and np.isfinite(vector).all()
            arr[pos] = vector

        for name, p in zip(ARMS, regional(tag, ids, y, q)[0][1]):
            add("region_" + name, p)
        for name, p in zip(("true", "shuffled"), neighbors(tag, ids, y, q)[1]):
            add("neighbors_" + name, p)
        with np.load(OUT / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["q"], q)
            n = len(z["cal"])
            add("anchor_binary", z["binary"][n:])
            add("anchor_teacher", z["teacher"][n:])
            for arm, p in zip(ARMS, z["joint"][:, n:, 2:].sum(2)):
                add("anchor_marginal_" + arm, p)
        for label, compatible in (("", False), ("compatible_", True)):
            for mode, (a, b, _) in variants(tag, ids, y, q, compatible=compatible).items():
                for i, arm in enumerate(ARMS):
                    if i != 2:
                        add(f"{label}{mode}_base_{arm}", a[i])
                    add(f"{label}{mode}_expanded_{arm}", b[i])
        with np.load(ART / "hypothetical_difficulty_d05" / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            for view, raw in zip(("pooled", "ordinary", "region"), z["new"]):
                for arm, p in zip(ARMS, raw):
                    add(f"hypothesis_{view}_{arm}", p)
        with np.load(ART / "hypothetical_difficulty_d05" / f"{tag}_mixture.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            for arm, p in zip(("true", "random_labels", "shuffled_teachers", "plugin"), z["new"]):
                add("mixture_" + arm, p)
    keys = list(bank)
    native = np.stack(list(bank.values()))
    assert np.isfinite(native).all() and ((native >= 0) & (native <= 1)).all()
    dissent = (native >= 0.5) != vote
    wrong = truth != vote

    def counts(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    any_vote = dissent.any(axis=0)
    primary = (
        "region_true",
        "first_expanded_true",
        "pooled_expanded_true",
        "compatible_pooled_expanded_true",
        "hypothesis_pooled_true",
        "mixture_true",
        "neighbors_true",
    )
    report = dict(
        prior_errors=prev["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=counts(any_vote),
        primary_union=counts(dissent[[keys.index(m) for m in primary]].any(axis=0)),
        primary=list(primary),
        remaining=int((eligible & wrong & ~any_vote).sum()),
        heads={n: counts(v) for n, v in zip(keys, dissent)},
        note="Counts describe held training bookings. Repeated decisions across candidates and controls are counted once in each union. Oracle bounds are excluded.",
    )
    return report, held, vote, eligible & ~any_vote


if __name__ == "__main__":
    result, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["any_native"], result["remaining"], flush=True)
