"""Transfer a sleeper-only spatial risk map through an activity-dependent two-state mixture."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ROOT
from learn_three_action_repair_policy_d02 import OUT as REFERENCES, TAGS
from paired_view_interactions_n28 import matrices
from posterior_cabin_segments_n30 import geometry, posterior, SHIFTS
from scored_missing_receipts_d01 import load

REPORT = ROOT / "reports/nov23_matched_learning_curve/transfer_sleeping_cabin_exposure_d02.json"


def spatial_map(train, query, asleep, origin, lane, bins, sham, labels, group):
    """Estimate the origin/lane level with shrinkage and integrate over spatial partitions."""
    donors = train[asleep[train]]
    assert not np.isin(group[donors], group[query]).any()
    rate = (1 + labels[donors].sum()) / (2 + len(donors))
    prediction = np.empty((len(query), 2))
    for loc in np.unique(origin[query]):
        same_origin = donors[origin[donors] == loc]
        origin_rate = (12 * rate + labels[same_origin].sum()) / (12 + len(same_origin))
        for side in np.unique(lane[query[origin[query] == loc]]):
            asks = (origin[query] == loc) & (lane[query] == side)
            rows = same_origin[lane[same_origin] == side]
            p = (20 * origin_rate + labels[rows].sum()) / (20 + len(rows))
            if side == "?" or not len(rows):
                prediction[asks] = p
                continue
            unique, counts = np.unique(group[rows], return_counts=True)
            weight = 1. / counts[np.searchsorted(unique, group[rows])]
            for col, address in enumerate((sham, bins)):
                mix = posterior(address[rows], np.full(len(rows), logit(p)), labels[rows], weight)
                prediction[asks, col] = mix[address[query[asks]]] @ expit(logit(p) + SHIFTS)
    return prediction


def fit_mixture(x, asleep, y, cabin):
    """The cabin component is observed for sleepers. The activity model estimates it for others."""
    selected = ~asleep
    x, y, cabin = x[selected], y[selected], cabin[selected]
    width = x.shape[1]
    penalties = np.r_[np.full(width, 3.), np.full(width, 12.)]
    start = np.zeros(2 * width)
    start[width] = -1.6
    penalties[[0, width]] = .3

    def loss(weights):
        away = expit(x @ weights[:width])
        on_board = expit(x @ weights[width:])
        score = (away * (1 - on_board) + cabin * on_board).clip(1e-7, 1 - 1e-7)
        residual = (score - y) / (score * (1 - score))
        first = x.T @ (residual * (1 - on_board) * away * (1 - away))
        second = x.T @ (residual * (cabin - away) * on_board * (1 - on_board))
        cost = -np.where(y, np.log(score), np.log1p(-score)).sum()
        return cost + .5 * np.sum(penalties * (weights - start)**2), np.r_[first, second] + penalties * (weights - start)

    result = minimize(loss, start, method="L-BFGS-B", jac=True, options={"maxiter": 600, "ftol": 1e-10})
    assert result.success, result.message
    return result.x[:width], result.x[width:]


def assess(scores, target, champion, mask):
    decision = scores[mask] >= .5
    wrong = champion[mask] != target[mask]
    correct = decision == target[mask]
    return dict(rows=int(mask.sum()), correct=int(correct.sum()), fixed=int((correct & wrong).sum()),
                harmed=int((~correct & ~wrong).sum()), log_loss=float(log_loss(target[mask], scores[mask])))


def run():
    ids, y, champion, known, later, *_ = load()
    frame = pd.concat([pd.read_csv(ROOT / "data/raw" / f"{name}.csv")
                       for name in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    n = len(y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    lane, bins, sham = geometry(frame)
    origin = frame.HomePlanet.fillna("?").to_numpy(str)
    sleep = frame.CryoSleep.eq(True).to_numpy()
    awake = frame.CryoSleep.eq(False).to_numpy()
    reg, bills, _, party = matrices(frame)
    fixed = np.c_[reg, bills, party, pd.get_dummies(lane, dtype=float)]
    cabin_number = pd.to_numeric(frame.Cabin.str.split("/").str[1])
    sector = np.floor(cabin_number / (cabin_number.groupby(lane).transform("max") + 1) * 20).to_numpy()
    scopes = {"all": known, "later": later, "sleep": known & sleep[:n], "awake": known & awake[:n],
              "earth_g_awake": known & awake[:n] & (origin[:n] == "Earth") & np.isin(lane[:n], ["GS", "GP"]),
              "awake_hot_area": known & awake[:n] & (origin[:n] == "Earth") & (lane[:n] == "GS")
                                & (sector[:n] >= 9) & (sector[:n] < 15)}
    report = {"reference": 59199611, "replay_correct": int((champion[:n][known] == y[known]).sum()),
              "method": __doc__, "splits": {}}
    for tag in TAGS:
        outcomes = {}
        visited = np.zeros(len(ids), bool)
        for k in range(5):
            with np.load(REFERENCES / f"{tag}_{k}_references.npz") as z:
                t, q, bank, tree = [z[a] for a in ("train", "query", "bank", "query_scores")]
                np.testing.assert_array_equal(z["ids"], ids)
                np.testing.assert_array_equal(z["y_train"], y[t])
            assert not later[t].any() and not visited[q].any()
            visited[q] = True
            maps = np.empty((len(t), 2))
            for h in range(3):
                mask = bank[t] == h
                maps[mask] = spatial_map(t[~mask], t[mask], sleep, origin, lane, bins, sham, y, groups)
            query_map = spatial_map(t, q, sleep, origin, lane, bins, sham, y, groups)
            x = np.c_[np.ones(len(ids)), ((fixed - fixed[t].mean(0)) / fixed[t].std(0).clip(.15)).clip(-6, 6)]
            outputs = {"tree": tree.mean(1)}
            for j, name in enumerate(("permuted", "physical")):
                away, gate = fit_mixture(x[t], sleep[t], y[t], maps[:, j])
                gate_weight = np.where(sleep[q], 1., expit(x[q] @ gate))
                outputs[name] = gate_weight * query_map[:, j] + (1 - gate_weight) * expit(x[q] @ away)
                plain_t = np.c_[x[t, 1:], logit(maps[:, j]), sleep[t] * logit(maps[:, j])]
                plain_q = np.c_[x[q, 1:], logit(query_map[:, j]), sleep[q] * logit(query_map[:, j])]
                ordinary = LogisticRegression(C=.33, max_iter=600).fit(plain_t, y[t])
                outputs["direct_" + name] = ordinary.predict_proba(plain_q)[:, 1]
            margin = np.abs(logit(outputs["tree"].clip(.001, .999))) * np.where(champion[q], 1., -1.)
            outputs["champion_spatial_increment"] = expit(margin + logit(outputs["physical"]) - logit(outputs["permuted"]))
            for key, value in outputs.items():
                if key not in outcomes:
                    outcomes[key] = np.empty(len(ids))
                outcomes[key][q] = value
        assert visited.all()
        report["splits"][tag] = {"scopes": {scope: {model: assess(p[:n], y, champion[:n], mask)
                         for model, p in outcomes.items()} for scope, mask in scopes.items()},
                         "test_changes": {key: int(((p[n:] >= .5) != champion[n:]).sum()) for key, p in outcomes.items()}}
        print(tag, [(scope, info["physical"]["correct"] - info["permuted"]["correct"],
                            info["champion_spatial_increment"]["fixed"] - info["champion_spatial_increment"]["harmed"])
                    for scope, info in report["splits"][tag]["scopes"].items()], flush=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
