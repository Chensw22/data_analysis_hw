"""Compare every distinct unscored full test CSV in the artifact archive with release 59194640."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT
from audit_next_primary_candidate_n30 import official_files
from export_budget_quarter_n23 import source
from five_scored_releases_d01 import load as fifth
from full_roster_conditional_pool_n23 import banks, data
from six_scored_releases_d01 import load

STUDY = ROOT / 'reports/nov23_matched_learning_curve'
REPORT = STUDY / 'inventory_all_frozen_forecasts_d01.json'


def cold_orders(groups, folds):
    clean = np.empty(len(folds), bool)
    for k in np.unique(folds):
        held = folds == k
        clean[held] = ~np.isin(groups[held], groups[~held])
    return clean


def run():
    ids, y, current, known, later, six, _ = load()
    n = len(y)
    previous = fifth()[2]
    difference = (current[:n] == y).astype(int) - (previous[:n] == y)
    groups = np.array([s[:4] for s in ids])
    test = pd.DataFrame({'PassengerId':ids[n:]})
    scored, _, missing = official_files(ids[n:])
    assert not missing
    official = {p.tobytes() for p, _, _ in scored.values()}
    files = defaultdict(list)
    for f in sorted(ART.rglob('*.csv')):
        with f.open(encoding='utf-8-sig') as stream:
            header = stream.readline().strip().split(',')
        if set(header) != {'PassengerId', 'Transported'} or len(header) != 2:
            continue
        rows = pd.read_csv(f)
        if len(rows) != len(test):
            continue
        assert rows.PassengerId.is_unique and rows.Transported.dtype == bool
        votes = rows.set_index('PassengerId').Transported.loc[test.PassengerId].to_numpy()
        files[votes.tobytes()].append(str(f.relative_to(ART)))
    assert official <= set(files)
    pending = {paths[0]: np.frombuffer(v, bool) for v, paths in files.items() if v not in official}
    assert all(len(files[v.tobytes()]) == 1 for v in pending.values())
    result = {name:{'test_changed':int((v != current[n:]).sum())} for name, v in pending.items()}

    # Net against the sixth release equals net against the fifth minus the
    # difference in incumbent correct counts on exactly the same evaluation rows.
    old = json.loads((STUDY/'rebase_unscored_exports_d01.json').read_text())['candidates']
    for name, folds in old.items():
        row = result[name+'/submission.csv']
        row['held_order_net'] = {}
        for tag, scores in folds.items():
            if '_increment_vs_queued' in tag:
                continue
            if name.startswith('proposal_n23_'):
                with np.load(ART/f'nov23_broad_partition_evidence/{tag}.npz') as z:
                    rows = z['row']
                    np.testing.assert_array_equal(z['y'], y[rows])
                    mask = known[rows] & cold_orders(groups[rows], z['fold'])
                    assert int(mask.sum()) == scores['clean_local_length']
            else:
                rows = np.arange(n)
                mask = known
            if 'entire_old_file' in scores:
                fixed = scores['entire_old_file']['whole_order']
            else:
                fixed = scores['original_file']['all']
            row['held_order_net'][tag] = int(fixed['fixed'] - fixed['harmed'] - difference[rows][mask].sum())

    def record(path, rows, pred, fold):
        assert len(np.unique(rows)) == len(rows)
        scope = known[rows] & cold_orders(groups[rows], fold)
        gain = (pred == y[rows]).astype(int) - (current[rows] == y[rows])
        out = result[path]
        out['held_order_net'] = {'historical':int(gain[scope].sum())}
        out['historical'] = dict(local_rows=int(scope.sum()), fixed=int((scope & (gain==1)).sum()),
            harmed=int((scope & (gain==-1)).sum()), shared_fixed=int((scope & six[rows] & (gain==1)).sum()),
            shared_harmed=int((scope & six[rows] & (gain==-1)).sum()))
    index = pd.Index(ids[:n])
    sources = [('nov21_fn_recovery','oof','target'), ('nov21_party_negative','oof','target'),
               ('nov21_case_checks','local_rows','observed'), ('nov21_case_checks','berth_local_rows','target'),
               ('nov21_case_checks','likelihood_local_rows','target')]
    for folder, fname, truth in sources:
        d = pd.read_csv(ART/folder/(fname+'.csv'))
        rows = d.row.to_numpy() if 'row' in d else index.get_indexer(d.PassengerId)
        assert (rows>=0).all()
        np.testing.assert_array_equal(d[truth],y[rows])
        for col in d:
            key = folder+'/'+col+'.csv'
            if key in pending:
                assert d[col].dtype == bool
                record(key,rows,d[col].to_numpy(),d['fold'].to_numpy())
    name = 'nov25_solo_conditional_splines/submission.csv'
    with np.load(ART/'nov25_solo_conditional_splines/scores.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids)
        spline = z['p']
    solo = ~pd.Series(groups).duplicated(keep=False).to_numpy()
    def select(s, p, anchor, v131, nine):
        # Equal positive weights on two log odds cross zero iff their probabilities sum to at least one.
        eligible = s & (nine == v131) & (nine == (anchor>=.5))
        return np.where(eligible, p.clip(.001,.999)+anchor.clip(.001,.999)>=1, nine)
    anchor_test = source('proposal_online_first_counts15',test)[0]
    v131_test = source('proposal_v131_party_consensus',test)[1]
    nine_test = source('proposal_n24_selected_dissent',test)[1]
    np.testing.assert_array_equal(select(solo[n:],spline[n:],anchor_test,v131_test,nine_test),pending[name])
    with np.load(ART/'nov25_historical_nine/historical.npz') as h, np.load(ART/'v108_exact_oof/oof.npz') as z:
        rows = h['rows']
        np.testing.assert_array_equal(rows,z['dev_ids'])
        np.testing.assert_array_equal(y[rows],h['y'])
        local = select(solo[rows],spline[rows],z['v96'],h['v131'],h['nine'])
        record(name,rows,local,h['fold'])
    assert all(r.get('held_order_net') for r in result.values())
    raw, labels, orders, fold = data()
    np.testing.assert_array_equal(ids[:n], raw.PassengerId)
    np.testing.assert_array_equal(labels, y)
    assert cold_orders(orders, fold).all() and cold_orders(orders, fold % 2).all()
    names, half, full = banks(raw, y, fold)
    models = {}
    for tag, scores in [('half', half), ('full', full)]:
        correct = (scores >= .5) == y[:, None]
        models[tag] = {name: dict(correct=int(correct[known, j].sum()),
            fixed=int(np.sum(known & six[:n] & (current[:n] != y) & correct[:, j])),
            harmed=int(np.sum(known & six[:n] & (current[:n] == y) & ~correct[:, j])))
            for j, name in enumerate(names)}
    report = dict(reference=59194640, scored_distinct=len(official), archived_distinct=len(files), unscored=len(pending),
        complete_model_correct_counts_and_six_agreement_changes=models, local_rows=int(known.sum()),
        incumbent_correct=int(np.sum(known & (current[:n]==y))), results=result,
        method='Deduplicate complete CSV files under artifacts by ordered test predictions. For the '
        '16 previously inventoried exports, update the old whole-file paired nets using the change in correct '
        'count of the two parents on identical held-order subsets. Match remaining working-file forecasts to '
        'archived historical folds. For the spline model reconstruct its scored nine-vote parent and the '
        'equal-odds test file, then apply the same recipe to the historical training rows. Historical panels '
        'have different training sets and do not share one evaluation population; the spline combines two '
        'archived fold layouts. Local measurements use previously examined labels.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    for key, row in result.items():
        print(key, row['test_changed'], min(row['held_order_net'].values()), max(row['held_order_net'].values()))


if __name__ == '__main__':
    run()
