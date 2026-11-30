"""Generate clean teacher mistakes inside each training fold and learn their exceptions at full scale."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import TAGS

OUT = ART / 'nov30_nested_consensus_error_students'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/nested_consensus_error_students_n30.json'


def boost():
    return lgb.LGBMClassifier(n_estimators=100, num_leaves=13, min_child_samples=40,
                              learning_rate=.065, reg_lambda=4, n_jobs=1, verbosity=-1)


def opinions(x, y, learn, ask):
    linear = LogisticRegression(C=1, max_iter=400).fit(x[learn], y[learn])
    nonlinear = boost().fit(x[learn], y[learn])
    return np.column_stack((linear.decision_function(x[ask]),
                            nonlinear.predict(x[ask], raw_score=True)))


def predict_fold(x, y, group, train, query):
    assert not np.isin(group[train], group[query]).any()
    held = np.full((len(train), 2), np.nan)
    for learn, bank in GroupKFold(3, shuffle=True, random_state=64167).split(train, groups=group[train]):
        assert not np.isin(group[train[learn]], group[train[bank]]).any()
        held[bank] = opinions(x, y, train[learn], train[bank])
    assert np.isfinite(held).all()
    external = opinions(x, y, train, query)
    train_x = np.column_stack((x[train], held))
    test_x = np.column_stack((x[query], external))
    reference = held.mean(axis=1) > 0
    common = (held[:, 0] >= 0) == (held[:, 1] >= 0)
    risk = []
    for selected in (np.ones(len(held), bool), common):
        features = np.column_stack((train_x, reference.astype(int)))
        query_sign = (external.mean(axis=1) > 0).astype(int)
        check = np.column_stack((test_x, query_sign))
        student = boost().fit(features[selected], (y[train] != reference)[selected])
        risk.append(student.predict(check, raw_score=True))
    return np.column_stack((external, *risk))


def main():
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    x = np.column_stack(matrices(frame))
    group = frame.PassengerId.str[:4].to_numpy()
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, b, known, later = (a[k] for k in ('ids','y','reference','known','later'))
        common = a['historical_quiet'] | a['other_common']
        unopposed = common & ~(a['votes'].sum(0) >= 2).any(1)
    np.testing.assert_array_equal(ids, frame.PassengerId.to_numpy(str))
    idx = pd.Index(ids)
    n = len(y)
    OUT.mkdir(exist_ok=True)
    plans = {}
    native = {}
    for tag in TAGS:
        raw = np.full((len(ids), 4), np.nan)
        for k in range(8):
            with np.load(FOLDS / f'{tag}_{k}.npz') as z:
                train = z['t']
                query = idx.get_indexer(z['ids'])
                assert (query >= 0).all() and np.isnan(raw[query]).all()
                np.testing.assert_array_equal(z['labels'], y[train])
            raw[query] = predict_fold(x, y, group, train, query)
        assert np.isfinite(raw).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, scores=raw)
        teacher = raw[:, :2].mean(1) > 0
        native_agree = (raw[:, 0] >= 0) == (raw[:, 1] >= 0)
        full, consensus = (raw[:, 2:] > 0).T
        native[tag] = dict(teacher=float((teacher[:n] == y).mean()),
                           revised=float(((teacher ^ (native_agree & full & consensus))[:n] == y).mean()))
        comparable = native_agree & (teacher == b)
        plans[tag] = dict(full_masked=comparable & full, consensus_only=comparable & consensus,
                          both=comparable & full & consensus)
        print(tag, native[tag], flush=True)
    sets = list(plans.values())
    plans['majority'] = {k: np.stack([s[k] for s in sets]).sum(0) >= 2 for k in sets[0]}
    def measure(mask):
        return dict(all=count(mask[:n], known, y != b[:n]), later=count(mask[:n], later, y != b[:n]),
                    test=int(mask[n:].sum()))
    areas = dict(all=np.ones(len(ids),bool), four_agree=common, all_nine_unopposed=unopposed)
    results = {tag: {k: {d:measure(v & a) for d, a in areas.items()} for k,v in policies.items()}
               for tag,policies in plans.items()}
    results.update(native=native, method='In every outer fold, generate mistakes from fresh inner booking-held-out '
                   'linear and nonlinear teachers. Train error students using every training booking or only '
                   'two-teacher agreement. Revise the current file only if both teachers match its decision. '
                   'Student training does not use labels or decisions from the historical incumbent.')
    REPORT.write_text(json.dumps(results, indent=2) + '\n')
    print(results['majority'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
