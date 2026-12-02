"""Estimate age assortment of fellow travelers without outcomes and test its incremental value."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scored_missing_receipts_d01 import load

ROOT = Path(__file__).resolve().parent
REFERENCES = ROOT / 'artifacts/dec02_three_action_repair_policy'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/travel_party_age_assortment_d02.json'
PROTOCOLS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')


def group_design(frame):
    age = frame.Age.fillna(-1).to_numpy(int)
    assert (age < 80).all()
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    size = np.bincount(group)[group]
    planet = frame.HomePlanet.fillna('?').to_numpy()
    rng = np.random.default_rng(82431)
    group_bank = rng.integers(2, size=group.max()+1)[group]
    left, right = [], []
    for members in frame.groupby(group).indices.values():
        have = members[age[members] >= 0]
        for row in have:
            others = have[have != row]
            left.extend([row] * len(others))
            right.extend(others)
    left, right = np.array(left), np.array(right)
    count = np.bincount(left, minlength=len(frame))
    weights = 1. / count[left]
    strata = np.where(size[left] <= 2, '2', '3+') + pd.Series(planet[left]).astype(str)
    strata = strata.to_numpy()
    def table(indices):
        histogram = np.zeros((80, 80))
        np.add.at(histogram, (age[left[indices]], age[right[indices]]), weights[indices])
        return gaussian_filter(histogram, sigma=2., mode='reflect')
    excess = np.zeros(len(left))
    pair_contrast = []
    for held in range(2):
        donor = group_bank[left] != held
        global_counts = table(donor)
        prior = global_counts / global_counts.sum()
        for category in np.unique(strata):
            retained = donor & (strata == category)
            query = (~donor) & (strata == category)
            if not query.any():
                continue
            hist = table(retained) + 100 * prior + 1e-5
            joint = hist / hist.sum()
            log_ratio = np.log(joint / np.outer(joint.sum(1), joint.sum(0))).clip(-4., 4.)
            actual = log_ratio[age[left[query]], age[right[query]]]
            sham = log_ratio[age[left[query]], rng.permutation(age[right[query]])]
            excess[query] = actual
            pair_contrast.append([float((weights[query] * (actual - sham)).sum()), float(weights[query].sum())])
    gap = age[right] - age[left]
    basic_pair = np.column_stack((gap/40, abs(gap)/40, gap <= -18, gap >= 18, abs(gap) <= 8))
    graph_pair = np.column_stack((excess, excess**2, excess*(gap >= 18), excess*(gap <= -18),
                                  excess*(abs(gap) <= 8), excess*(age[left] < 13)))
    def aggregate(fields):
        values = np.zeros((len(frame), fields.shape[1]))
        np.add.at(values, left, weights[:, None] * fields)
        return values
    available = count > 0
    basic = np.column_stack((available, aggregate(basic_pair), (np.maximum(age,0)/40)*available,
                             np.log1p(count), (frame.CryoSleep.eq(True).to_numpy()*available)))
    graph = aggregate(graph_pair)
    permuted = np.arange(len(frame))
    for loc in frame.groupby([planet, np.digitize(age, [0, 13, 18, 30, 50]), size.clip(1,4), available]).indices.values():
        permuted[loc] = rng.permutation(loc)
    delta, total = np.sum(pair_contrast, axis=0)
    return dict(gaps=basic, age_assortment=np.c_[basic, graph], permuted_assortment=np.c_[basic, graph[permuted]]), available, dict(
        comparable_passengers=int(available.sum()), directed_pairs=len(left), held_age_pair_log_ratio_over_shuffled=float(delta/total))


def residual(fields, train, query, base, reference, y):
    def design(rows, scores):
        return np.c_[np.ones(len(rows)), scores, fields[rows]]
    x = design(train, base)
    regularization = np.r_[1., 2., np.full(fields.shape[1], 8.)]
    def objective(w):
        linear = base + x @ w
        loss = np.logaddexp(0., linear).sum() - y @ linear + .5 * np.dot(regularization, w * w)
        return loss, x.T @ (expit(linear)-y) + regularization*w
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=300, ftol=1e-11, gtol=1e-6))
    if not result.success:
        raise RuntimeError(result.message)
    return reference + design(query, reference) @ result.x


def measure(change, before, y, mask):
    wrong = before[:len(y)] != y
    repaired = int((change[:len(y)] & wrong & mask).sum())
    harmed = int((change[:len(y)] & ~wrong & mask).sum())
    return dict(repaired=repaired, harmed=harmed, net=repaired-harmed, size=int(mask.sum()))


def main():
    ids, y, parent, known, later, _, persistent, _ = load()
    fields = ['PassengerId', 'Age', 'HomePlanet', 'CryoSleep']
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{part}.csv', usecols=fields) for part in ('train','test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    with np.load(REFERENCES/'design.npz') as saved:
        np.testing.assert_array_equal(ids, saved['ids'])
        np.testing.assert_array_equal(y, saved['y'])
        group, reserved, folds = (saved[k] for k in ('group','reserved','folds'))
    representations, applicable, data = group_design(frame)
    n = len(y)
    masks = dict(matched=known, eligible=known & applicable[:n], later=later,
                 later_eligible=later & applicable[:n], persistent=known & persistent[:n])
    def summarize(change, before):
        return {scope:measure(change, before, y, mask) for scope,mask in masks.items()}
    results, decisions = {}, []
    for tag, fold in zip(PROTOCOLS, folds, strict=True):
        logits = {key: np.full(len(ids), np.nan) for key in representations}
        for k in range(5):
            with np.load(REFERENCES/f'{tag}_{k}_references.npz') as saved:
                np.testing.assert_array_equal(ids, saved['ids'])
                train, query = saved['train'], saved['query']
                np.testing.assert_array_equal(saved['y_train'], y[train])
                np.testing.assert_array_equal(query, np.flatnonzero(fold == k))
                assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
                base = logit(saved['train_scores'].mean(axis=1).clip(.001,.999))
                reference = logit(saved['query_scores'].mean(axis=1).clip(.001,.999))
            for key, x in representations.items():
                logits[key][query] = residual(x,train,query,base,reference,y[train])
        assert all(np.isfinite(z).all() for z in logits.values())
        coarse, actual, sham = (logits[key] >= 0 for key in ('gaps','age_assortment','permuted_assortment'))
        decisions.append(applicable & (actual != parent) & (actual != coarse) & (actual != sham))
        results[tag] = dict(against_gap_control=summarize(applicable & (actual != coarse), coarse),
                            against_permuted=summarize(applicable & (actual != sham), sham))
    replicate = np.sum(decisions, axis=0) >= 2
    result = dict(reference=59199611, data=data, folds=results, repeat_against_parent=summarize(replicate, parent),
                  changed_test=int(replicate[n:].sum()), protocol='Two disjoint booking halves estimate label-free age-pair density ratios conditional on planet and party size. Supervised calibrations use archived independently held-out tree predictions; train/outer query and reserved bookings are disjoint. The same late bookings recur across protocols. Only passengers with another recorded age can change. Parent retrospective predictions are a comparator, never a training target.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['repeat_against_parent']), data)

if __name__ == '__main__':
    with threadpool_limits(1):
        main()
