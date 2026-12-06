"""Recover the archived spending forecast after projecting out scored revisions."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
import scored_context_incumbent as stages
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.combine_context_exports import SPENDING, verified_export
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.scored_ancestry_refit_d06.run import data, first, log_odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ART = ROOT / "artifacts/spending_sibling_residual_d06"
REPORT = ROOT / "reports" / ART.name
ARMS = ("residual", "original", "common", "shuffled")


def projection(fit_x, fit_y, weight, query_x):
    weight = weight / weight.sum()
    mean = weight @ fit_x
    scale = np.sqrt(weight @ ((fit_x - mean) ** 2)).clip(1e-10)
    design = (fit_x - mean) / scale
    intercept = weight @ fit_y
    gram = design.T @ (weight[:, None] * design)
    beta = np.linalg.solve(gram + .01 * np.eye(gram.shape[0]), design.T @ (weight * (fit_y - intercept)))
    prediction = intercept + ((query_x - mean) / scale) @ beta
    return prediction


def forecast(source, q, x, delta, center, state, group):
    assert not np.isin(group[source], group[q]).any()
    _, inv, count = np.unique(group[source], return_inverse=True, return_counts=True)
    weight = 4 * center[source] * (1 - center[source]) / count[inv]
    predicted = np.empty(len(q))
    for paid in (False, True):
        include = (state[source] >= 2) == paid
        rows = (state[q] >= 2) == paid
        selected = source[include]
        predicted[rows] = projection(x[selected], delta[selected], weight[include], x[q[rows]])
    residual = delta[q] - predicted
    shuffled = residual.copy()
    strata = 5 * state[q] + np.minimum(4, (center[q] * 5).astype(int))
    rng = np.random.default_rng(39174)
    for cell in np.unique(strata):
        mask = strata == cell
        shuffled[mask] = rng.permutation(residual[mask])
    effects = np.stack([residual, delta[q], predicted, shuffled])
    np.testing.assert_allclose(effects[0] + effects[2], effects[1], atol=1e-13, rtol=0)
    return effects, replay(center[q], .5, expit(effects), 1., 1e-7)


def main():
    ids, y, members, x, known, late, state = data()
    n = len(y)
    center = members.mean(1)
    group = ids.astype("U4")
    parent = first()[2]
    sibling = stages.load()[2]
    cluster = stages.load_cluster()[2]
    delta = log_odds(sibling) - log_odds(cluster)
    with np.load(ART.parent / "causilo_spending_context_full.npz") as saved:
        np.testing.assert_array_equal(ids, saved["ids"])
        original_history = log_odds(saved["revised"][:n][known]) - log_odds(parent[:n][known])
    original_test, _ = verified_export(SPENDING, ids[n:])
    np.testing.assert_allclose(delta[:n][known], original_history, atol=1e-9, rtol=0)
    np.testing.assert_allclose(delta[n:], log_odds(original_test) - log_odds(parent[n:]), atol=1e-9, rtol=0)
    observed = np.flatnonzero(known & ~late)
    outcomes = np.full((4, n), np.nan)
    moved = np.full((4, len(ids)), np.nan)
    r = {"protocol": sha256(REPORT / "protocol.json"), "folds": {}}
    for tag in ("fold0", "fold1", "fold2", "fold3", "fold4", "full"):
        _, q = get_rows(tag)
        source = observed[~np.isin(group[observed], group[q])]
        effects, score = forecast(source, q, x, delta, center, state, group)
        moved[:, q] = effects
        if tag != "full":
            outcomes[:, q] = score
            r["folds"][tag] = {name: comparison(y[q], center[q], prob) for name, prob in zip(ARMS, score)}
        else:
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            r["changed_test"] = {name: int(np.sum((p >= .5) != (center[q] >= .5))) for name, p in zip(ARMS, score)}
    for label, mask in (("overall", known), ("later", late)):
        r[label] = {name: comparison(y[mask], center[:n][mask], p[mask]) for name, p in zip(ARMS, outcomes)}
    r["held_r2"] = float(1 - np.sum(moved[0, :n][known] ** 2) / np.sum((delta[:n][known] - delta[:n][known].mean()) ** 2))
    h, l = (r[label]["residual"]["net"] for label in ("overall", "later"))
    r["eligible"] = bool(r["changed_test"]["residual"] and h >= 0 and l >= 0 and h + l > 0)
    ART.mkdir(exist_ok=True)
    pack = ART / "forecast.npz"
    np.savez_compressed(pack, ids=ids, y=y, known=known, late=late, center=center, effect=moved, held=outcomes)
    r["archive"] = sha256(pack)
    if r["eligible"]:
        freeze(ids[q], center[q], np.full(len(q), .5), expit(moved[0, q]), score[0], r,
               version="rank_first_spending_sibling_residual", weight=1.)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print(h, l, r["changed_test"], r["eligible"], flush=True)


if __name__ == "__main__":
    main()
