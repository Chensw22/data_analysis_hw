"""Fit and confirm shallow passenger-score threshold trees on independent bookings."""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / "dec01_optimize_honest_boundary_tree"
REPORT = ROOT / "reports" / "nov23_matched_learning_curve" / "optimize_honest_boundary_tree_d01.json"
FOLDS = ("boundary-46471", "boundary-82913", "contiguous")
THRESHOLDS = np.array([np.inf, .40, .46, .50, .52, .56, .60, .65, .72, .80, .90])
MIN_LEAF = 100


def probabilities(x, y, fit, query):
    models = (
        boost(),
        LogisticRegression(C=.4, max_iter=600),
        ExtraTreesClassifier(n_estimators=96, min_samples_leaf=9, max_features=.65,
                             n_jobs=2, random_state=29147),
    )
    return np.column_stack([
        model.fit(x[fit], y[fit]).predict_proba(x[query])[:, 1]
        for model in models
    ])


def raw_evidence(x, y, orders, fit, query):
    held = np.full((len(fit), 3), np.nan)
    for a, b in GroupKFold(n_splits=3, shuffle=True, random_state=55107).split(fit, groups=orders[fit]):
        assert not np.isin(orders[fit[a]], orders[fit[b]]).any()
        held[b] = probabilities(x, y, fit[a], fit[b])
    assert np.isfinite(held).all()
    return held, probabilities(x, y, fit, query)


def static_fields(frame, parent, orders):
    cabin = frame.Cabin.str.split("/", expand=True)
    bills = frame[FEES]
    count_paid = bills.gt(0).sum(axis=1)
    size = pd.Series(orders).map(pd.Series(orders).value_counts())
    values = {
        "parent_positive": parent,
        "solo": size.eq(1),
        "size_three_or_more": size.ge(3),
        "asleep": frame.CryoSleep.eq(True),
        "awake": frame.CryoSleep.eq(False),
        "earth": frame.HomePlanet.eq("Earth"),
        "europa": frame.HomePlanet.eq("Europa"),
        "mars": frame.HomePlanet.eq("Mars"),
        "young": frame.Age.lt(20),
        "over_45": frame.Age.ge(45),
        "no_recorded_purchase": count_paid.eq(0),
        "one_purchase": count_paid.eq(1),
        "three_purchases_or_more": count_paid.ge(3),
        "retail_purchase": bills[["FoodCourt", "ShoppingMall"]].gt(0).any(axis=1),
        "personal_purchase": bills[["RoomService", "Spa", "VRDeck"]].gt(0).any(axis=1),
        "missing_receipt_entry": bills.isna().any(axis=1),
        "starboard": cabin[2].eq("S"),
        "deck_g": cabin[0].eq("G"),
        "deck_f": cabin[0].eq("F"),
        "lower_decks": cabin[0].isin(["E", "F", "G"]),
    }
    return np.column_stack(list(values.values()))


def action_matrix(p, parent):
    against = np.where(parent, 1 - p.mean(1), p.mean(1))
    return against[:, None] >= THRESHOLDS


def indicators(p, fixed):
    disagreement = (p.min(1) < .5) & (p.max(1) >= .5)
    return np.column_stack([fixed, disagreement, np.ptp(p, axis=1) > .15])


def objective_edits(net, edits, penalty):
    return net - penalty * np.sqrt(edits)


def best_depth_two(fields, actions, wrong, rows, depth, penalty):
    # At a fixed split, optimize both child thresholds via all candidates.
    # Recursively evaluating every root yields the exact best depth-two tree
    # for this additive leaf objective and its predeclared split features.
    fields = fields[rows].astype(float)
    edits = actions[rows].astype(float)
    gains = np.where(wrong[rows], 1., -1.)[:, None] * edits
    def terminal(net, action_count):
        utility = objective_edits(net, action_count, penalty)
        selected = utility.argmax(axis=-1)
        return np.take_along_axis(utility, selected[..., None], axis=-1).squeeze(-1), selected
    def best_stump(select):
        a, g, z = edits[select], gains[select], fields[select]
        all_a, all_g = a.sum(axis=0), g.sum(axis=0)
        best, action = terminal(all_g, all_a)
        top_edits = z.T @ a
        top_gain = z.T @ g
        u, above = terminal(top_gain, top_edits)
        v, below = terminal(all_g - top_gain, all_a - top_edits)
        size = z.sum(axis=0)
        quality = np.where((size >= MIN_LEAF) & (len(z) - size >= MIN_LEAF), u + v - 2, -np.inf)
        idx = quality.argmax()
        if quality[idx] > best:
            return quality[idx], (int(idx), int(below[idx]), int(above[idx]))
        return best, int(action)
    all_rows = np.ones(len(fields), bool)
    if depth == 0:
        return int(terminal(gains.sum(axis=0), edits.sum(axis=0))[1])
    best, tree = best_stump(all_rows)
    for feature, z in enumerate(fields.astype(bool).T):
        if min(z.sum(), (~z).sum()) < MIN_LEAF:
            continue
        left, lower = best_stump(~z)
        right, higher = best_stump(z)
        if left + right - 2 > best:
            best, tree = left + right - 2, (feature, lower, higher)
    return tree


def apply(tree, fields, actions):
    result = np.zeros(len(fields), bool)
    leaves = np.zeros(len(fields), int)
    def walk(node, rows, branch):
        if isinstance(node, int):
            leaves[rows] = branch
            result[rows] = actions[rows, node]
            return
        feature, left, right = node
        z = fields[rows, feature]
        walk(left, rows[~z], 2*branch)
        walk(right, rows[z], 2*branch+1)
    walk(tree, np.arange(len(fields)), 1)
    return result, leaves


def confirm(rule, leaves, wrong, orders, rows, output, target_leaves, penalty):
    verified = output.copy()
    for leaf in np.unique(target_leaves[output]):
        local = rows[rule[rows] & (leaves[rows] == leaf)]
        _, book = np.unique(orders[local], return_inverse=True)
        net = np.bincount(book, weights=np.where(wrong[local], 1., -1.))
        # No confirm-bank refitting. Confirm using order-level variation.
        status = len(net) >= 3 and net.sum() > penalty * np.linalg.norm(net)
        if not status:
            verified[target_leaves == leaf] = False
    return verified


def propose(learn, ask, wrong, orders, inner):
    fields, actions = learn
    candidates, decisions = ask
    votes = []
    for i in range(3):
        build = np.flatnonzero(inner != i)
        check = np.flatnonzero(inner == i)
        assert not np.isin(orders[build], orders[check]).any()
        tree = best_depth_two(fields, actions, wrong, build, depth=2, penalty=1.)
        global_rule = best_depth_two(fields, actions, wrong, build, depth=0, penalty=1.)
        out = []
        for model in (global_rule, tree):
            raw, leaves = apply(model, fields, actions)
            selected, which = apply(model, candidates, decisions)
            out.extend([selected, confirm(raw, leaves, wrong, orders, check, selected, which, .75)])
        votes.append(out)
    return np.stack(votes).sum(0) >= 2


def main():
    ids, y, parent, known, later, common, quiet, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/"data"/"raw"/v) for v in ("train.csv", "test.csv")], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    orders = frame.PassengerId.str[:4].astype(int).to_numpy()
    x = np.column_stack(matrices(frame))
    fixed = static_fields(frame, parent, orders)
    wrong = y != parent[:n]
    early = known & ~np.isin(orders[:n], np.unique(orders[:n][later]))
    methods = ("global", "global_confirm", "tree", "tree_confirm")
    scopes = dict(all=known, common=known & common[:n], persistent=known & quiet[:n], later=later)
    def stats(mask):
        return {key: count(mask[:n], area, wrong) for key,area in scopes.items()} | {"test_changes": int(mask[n:].sum())}

    report = {}
    masks = []
    OUT.mkdir(exist_ok=True)
    for tag in FOLDS:
        fold = orders * 4 // (orders.max()+1) if tag == "contiguous" else allocation(orders, tag, 4)
        edits = np.zeros((len(ids), len(methods)+1), bool)
        for k in range(4):
            fit = np.flatnonzero(early & (fold[:n]!=k))
            ask = np.flatnonzero(fold==k)
            assert not np.isin(orders[fit], orders[ask]).any()
            held, p = raw_evidence(x, y, orders, fit, ask)
            local = indicators(held, fixed[fit]), action_matrix(held, parent[fit])
            out = indicators(p, fixed[ask]), action_matrix(p, parent[ask])
            inner = allocation(orders[fit], f"confirm-{tag}-{k}", 3)
            edits[ask,:-1] = propose(local, out, wrong[fit], orders[fit], inner).T
            edits[ask,-1] = (p.mean(1)>=.5) != parent[ask]
        labels = (*methods, "model_average")
        by_method = {name:stats(edits[:,i]) for i,name in enumerate(labels)}
        print(tag, {name:by_method[name]["all"] for name in labels}, flush=True)
        report[tag] = by_method
        masks.append(edits)
        np.savez_compressed(OUT/f"{tag}.npz",ids=ids,y=y,fold=fold,actions=edits,methods=labels)
    repeated = np.stack(masks).sum(0) >= 2
    report["repeated"] = {name:stats(repeated[:,i]) for i,name in enumerate(labels)}
    REPORT.write_text(json.dumps(dict(reference=59199611, result=report,
        method="Fit boosted trees, extra trees and linear logistic regression. Obtain internal held-order "
               "probabilities for threshold fitting. Jointly search all depth-two trees with preset binary "
               "split tests, each leaf imposing a minimum opponent probability; a global threshold is a "
               "matched no-split control. Net repairs receive a square-root edit-count penalty and each split "
               "costs two repairs. Confirm each chosen threshold on unseen training orders by group net "
               "variation. Require two of three inner-tree votes. The public anchor and historical cohorts "
               "were developed on observed training labels, and all later cohort orders are excluded from fits."
        ),indent=2)+"\n")
    print("repeated", report["repeated"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
