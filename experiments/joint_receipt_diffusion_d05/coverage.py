"""Track the separately trained binary contexts and the joint denoising receipt readouts."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.discrete_receipt_diffusion_d05.coverage import remaining as prior
from experiments.joint_receipt_diffusion_d05.evaluate import FAMILY, forecast as joint
from experiments.tabicl_receipt_auth_d05.binary import forecast as binary
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prev, held, vote, eligible = prior()
    ids, y, _, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        idx = np.searchsorted(np.flatnonzero(known), q)
        tag = f"fold{k}"

        def add(name, values):
            v = bank.setdefault(name, np.full(len(held), np.nan))
            assert np.isnan(v[idx]).all() and np.isfinite(values).all()
            v[idx] = values

        for name, read in (("joint", joint), ("binary", binary)):
            a, b = read(tag, ids, y, t, q)
            add(name + "_baseline", a)
            for method, row in zip(("direct", "shared"), b):
                for arm, v in zip(("true", "permuted"), row):
                    add(f"{name}_{method}_{arm}", v)
        with np.load(ART / "tabicl_receipt_auth_d05" / f"{tag}_binary.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            add("genuine_only", z["prob"][0])
    wrong = y[known] != vote

    def count(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    assert np.isfinite(np.stack(list(bank.values()))).all()
    masks = {k: (v >= 0.5) != vote for k, v in bank.items()}
    any_native = np.logical_or.reduce(list(masks.values()))
    report = dict(
        prior_errors=prev["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=count(any_native),
        primary=count(masks["joint_shared_true"] | masks["binary_shared_true"]),
        remaining=int((eligible & wrong & ~any_native).sum()),
        heads={k: count(v) for k, v in masks.items()},
    )
    assert report["prior_errors"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held, vote, eligible & ~any_native


if __name__ == "__main__":
    report, *_ = remaining()
    (ROOT / "reports" / FAMILY / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["any_native"], report["remaining"], flush=True)
