"""Evaluate the Dirichlet-multinomial law of observed dollar allocations on held-out bookings."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT
from learn_three_action_repair_policy_d02 import OUT as REFERENCES, TAGS
from scored_missing_receipts_d01 import load

REPORT = ROOT / "reports/nov23_matched_learning_curve/fit_budget_allocation_dispersion_d02.json"


def design(raw):
    fee = raw[FEES].to_numpy(float)
    observed = np.isfinite(fee)
    dollars = np.nan_to_num(fee)
    budget = np.log1p(dollars.sum(1))
    categories = pd.DataFrame({"deck": raw.Cabin.str[0], "origin": raw.HomePlanet})
    x = np.column_stack((np.ones(len(raw)), pd.get_dummies(categories, dummy_na=True, dtype=float),
                         (budget - 7) / 2, ((budget - 7).clip(0) / 2) ** 2,
                         (raw.Age.fillna(28) - 28) / 20, raw.CryoSleep.eq(True)))
    return dollars, observed, x


def evaluate(dollars, observed, design, beta, gradient=False):
    eta = design @ beta
    alpha = np.exp(eta.clip(-9, 7)) * observed
    concentration = alpha.sum(1).clip(1e-8)
    # Integrating out unobserved services leaves the allocation conditional on the observed subtotal.
    # The multinomial coefficient is identical for the two outcome hypotheses.
    subtotal = dollars.sum(1)
    compatibility = np.where(observed, alpha, 1.0)
    score = gammaln(concentration) - gammaln(concentration + subtotal)
    score += (gammaln(compatibility + dollars) - gammaln(compatibility)).sum(1)
    if not gradient:
        return score
    direction = (digamma(concentration) - digamma(concentration + subtotal))[:, None]
    direction = (direction + digamma(compatibility + dollars) - digamma(compatibility))
    return score, design.T @ (alpha * direction * (abs(eta - eta.clip(-9, 7)) < 1e-12))


def fit(dollars, observed, x, train, query):
    selected = train[(dollars[train].sum(1) > 0) & (observed[train].sum(1) > 1)]
    tx, to, td = x[selected], observed[selected], dollars[selected]
    penalty = np.full((x.shape[1], 5), 7.0)
    penalty[0] = 0.1

    def objective(vector):
        beta = vector.reshape(penalty.shape)
        scores, grad = evaluate(td, to, tx, beta, gradient=True)
        return -scores.sum() + .5 * np.sum(penalty * beta ** 2), (-grad + penalty * beta).ravel()

    solved = minimize(objective, np.zeros(penalty.size), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-13, "maxiter": 200})
    assert solved.success, solved.message
    return evaluate(dollars[query], observed[query], x[query], solved.x.reshape(penalty.shape))


def stack(x, y, query):
    model = LogisticRegression(C=1, max_iter=500).fit(x, y)
    return model.decision_function(query)


def metrics(pred, y, champion, mask):
    return {name: {"correct": int((decision[mask] == y[mask]).sum()),
                   "fixed": int(((decision != champion) & (decision == y) & mask).sum()),
                   "harmed": int(((decision != champion) & (decision != y) & mask).sum())}
            for name, decision in pred.items()}


def run():
    ids, y, champion, known, later, *_ = load()
    frame = pd.concat([pd.read_csv(ROOT / "data/raw" / f"{name}.csv")
                       for name in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId.to_numpy())
    n = len(y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    dollars, observed, x = design(frame)
    report = {"reference": 59199611, "method": __doc__, "splits": {}}
    for tag in TAGS:
        all_pred = {key: np.zeros(len(ids), bool) for key in
                    ("champion", "trees", "trees_with_allocation", "champion_with_allocation_increment")}
        seen = np.zeros(len(ids), bool)
        for k in range(5):
            with np.load(REFERENCES / f"{tag}_{k}_references.npz") as z:
                t, q, bank, tree_t, tree_q = [z[a] for a in
                    ("train", "query", "bank", "train_scores", "query_scores")]
                np.testing.assert_array_equal(z["ids"], ids)
                np.testing.assert_array_equal(z["y_train"], y[t])
            assert not seen[q].any() and not later[t].any()
            seen[q] = True
            training = np.empty(len(t))
            future = []
            for h in range(3):
                selected = bank[t] == h
                source, ask = t[~selected], np.r_[t[selected], q]
                assert not np.isin(group[source], group[ask]).any()
                hypothesis = [fit(dollars, observed, x, source[y[source] == label], ask) for label in (False, True)]
                evidence = (hypothesis[1] - hypothesis[0]).clip(-12, 12)
                training[selected] = evidence[:selected.sum()]
                future.append(evidence[selected.sum():])
            native_t, native_q = [logit(trees.clip(.001, .999)) for trees in (tree_t, tree_q)]
            base = stack(native_t, y[t], native_q)
            augmented = stack(np.c_[native_t, training], y[t], np.c_[native_q, np.mean(future, axis=0)])
            all_pred["champion"][q] = champion[q]
            all_pred["trees"][q] = base >= 0
            all_pred["trees_with_allocation"][q] = augmented >= 0
            # The champion archive has binary outputs. Use the clean trees' absolute margin as a proxy.
            anchor = np.where(champion[q], abs(base), -abs(base))
            all_pred["champion_with_allocation_increment"][q] = anchor + augmented - base >= 0
        assert seen.all()
        comparable = {key: p[:n] for key, p in all_pred.items()}
        overall = metrics(comparable, y, champion[:n], known)
        late = metrics(comparable, y, champion[:n], later)
        report["splits"][tag] = {"overall": overall, "later": late,
                                 "test_changes": {key: int((p[n:] != champion[n:]).sum())
                                                  for key, p in all_pred.items()}}
        print(tag, overall, late, flush=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
