"""Evaluate cached completion contrasts against the scored cluster-only incumbent."""
import argparse
import json

import numpy as np

from evaluate import OUT, REPORT, adjust, stats
from scored_context_incumbent import load_cluster


def replay(name):
    ids, y, full_parent, known, later = load_cluster()
    parent = full_parent[:len(y)]
    with np.load(OUT / f"{name}.npz") as saved:
        np.testing.assert_array_equal(saved["ids"], ids[:len(y)])
        np.testing.assert_array_equal(saved["known"], known)
        selected = saved["evaluated"]
        gap = saved["gap"]
        native, conditional, marginal = (saved[key] for key in ("native", "conditional", "marginal"))
    assert np.all(~selected | known)
    for probability in (native, conditional, marginal):
        np.testing.assert_array_equal(np.isfinite(probability), selected)
    comparisons = {
        "conditional_minus_native": adjust(parent, conditional, native),
        "conditional_minus_marginal": adjust(parent, conditional, marginal),
        "marginal_minus_native": adjust(parent, marginal, native),
    }
    cohorts = {
        "all": selected,
        "early": selected & ~later,
        "later": selected & later,
        "incomplete": selected & gap,
        "complete": selected & ~gap,
    }
    for k in range(5):
        with np.load(OUT / f"fold{k}_scores.npz") as fold:
            in_fold = selected & np.isin(ids[:len(y)], fold["ids"])
        if in_fold.any():
            cohorts[f"fold{k}"] = in_fold
    result = {
        "reference": "59258194",
        "public_score": 0.83329,
        "weight": 0.5,
        "mode": name,
        "results": {
            label: {arm: stats(y, parent, probability, mask) for arm, probability in comparisons.items()}
            for label, mask in cohorts.items()
        },
        "paired_fused_conditional_against_fused_marginal": {
            label: stats(y, comparisons["marginal_minus_native"], comparisons["conditional_minus_native"], mask)
            for label, mask in cohorts.items()
        },
    }
    (REPORT / f"{name}_59258194.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, json.dumps(result["results"]["all"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=["screen_query", "all_folds_query", "screen_matched"])
    for name in parser.parse_args().names:
        replay(name)
