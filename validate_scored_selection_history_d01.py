"""Compare deployment-time paired evidence with scores of consecutive official submissions."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from age_hazard_evidence_n29 import ART, ROOT

REPORTS = ROOT / 'reports'
STUDY = REPORTS / 'nov23_matched_learning_curve'
OUT = STUDY / 'validate_scored_selection_history_d01.json'
DIRECTION = 'proposal_n27_directional_foundation'
# Paths to the deployed rule. Retain the original/random verification when alternatives were reported.
SOURCES = {
    'n27_conditional_party_allocation': ('conditional_party_allocation', 'random.rules.supported_increment.scopes'),
    'n27_complete_receipt_average': ('', 'results.random_average_random_calibrated.scopes'),
    'n28_divided_manifest_axes': ('', 'random'),
    'n28_unanimous_architecture_opposition': ('standalone_architecture_opposition_n28','random'),
    'n28_deletion_confirmed_routes': ('','results.random.base'),
    'n28_unanimous_payment_dispatch': ('','results.random.'+DIRECTION),
    'n28_repeated_block_response': ('matched_block_response_export_n28','cohorts'),
    'n28_joint_foundation_raw': ('','evidence.random'),
    'n28_tied_raw_crosscheck': ('','evidence.random'),
    'n28_profile_and_bill_review': ('','evidence.random.42'),
    'n29_zero_receipt_density': ('','local.random'),
    'n29_basket_end_evidence': ('','local.random.both'),
    'n29_coupled_service_families': ('','local.random'),
    'n29_paying_service_partitions': ('','local.random'),
    'n29_origin_companion_spending': ('','local.random.union'),
    'n29_cabin_basket_concordance': ('','local.random'),
    'n29_missing_age_distribution': ('','local.random'),
    'n29_age_companion_retail': ('','validation.random'),
    'n29_age_joint_absence': ('','local.random'),
    'n30_routed_consensus_age_receipt': ('','results.1'),
    'n30_repeated_unbilled_age': ('','results.cross_3'),
    'n30_retained_tabnet': ('','paired.random'),
    'n30_solo_and_group_cabin_evidence': ('replay_combined_cabin_evidence_n30','paired.random'),
    'n30_paid_age_stage_corrections': ('','operators.2'),
    'n30_destination_and_zero_errors': ('','results.combined'),
    'n30_mixed_service_identity_evidence': ('','results.combined'),
    'n30_persistent_cabin_and_pair_evidence': ('','results.combined'),
    'n30_broad_cabin_placebo_check': ('',''),
    'n30_consensus_profile_twins': ('','local'),
    'n30_receipt_and_consensus_review': ('','results.combined'),
    'd01_paid_balanced_matches': ('','local'),
    'd01_route_archived_challenges_by_passenger': ('','validation.random')
}


def read(path):
    return json.loads(path.read_text())


def official(name):
    folder = REPORTS / name
    receipts = [r for path in (folder/'online_attempts').glob('*.json')
                if (r := read(path)).get('evaluation',{}).get('Status')=='COMPLETE']
    receipt, = receipts
    csv = ART / name / 'submission.csv'
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    assert digest == receipt['file_sha256'] == read(folder/'manifest.json')['sha256']
    test = pd.read_csv(csv)
    assert test.Transported.dtype == bool
    return test,digest,str(receipt['submission_ref']),float(receipt['evaluation']['Public Score']),receipt['started_at_utc'][:10]


def pair(row):
    return {k:int(row[k]) for k in ['fixed','harmed']}


def evidence():
    rows = {}
    day = read(STUDY/'paired_public_transfer_uncertainty.json')['2026-11-27']['edges']
    for e in day:
        rows[e['name']] = (e['parent'], pair(e['local']),pair(e['new_orders']), 'paired_public_transfer_uncertainty.json',e['target_changes'])
    for suffix,(source,key) in SOURCES.items():
        name = 'proposal_'+suffix
        path = STUDY/(source+'.json') if source else REPORTS/name/'selection.json'
        section = read(path)
        for k in key.split('.') if key else []:
            section = section[k]
        all_key = 'complete' if suffix=='n27_complete_receipt_average' else 'all'
        fresh, = [k for k in ['new_orders','later','fresh','new'] if k in section]
        parent = next(iter(read(REPORTS/name/'manifest.json')['parents']))
        rows[name] = (parent,pair(section[all_key]),pair(section[fresh]),str(path.relative_to(REPORTS))+'#'+key,section.get('test'))
    return rows


def test_pending_booking_allocation():
    from corroborated_booking_allocation_n28 import NAME, PARENT, final_decision, inputs
    from five_scored_releases_d01 import load
    ids,y,inc,known,later,_,_ = load()
    n = len(y)
    _,frame,original,_,_,first,edits,_,ordinary,_ = inputs()
    np.testing.assert_array_equal(original,y)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    native = first ^ edits
    np.testing.assert_array_equal(native[n:],official(PARENT)[0].Transported)
    with np.load(ART/'dec01_overlap_manifest_error_repairs/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        area = a['uncovered']
    stored = pd.read_csv(ART/NAME/'submission.csv')
    np.testing.assert_array_equal(stored.PassengerId,ids[n:])
    results = {}
    with np.load(ART/'nov28_complete_architecture_committee/scores.npz') as bank, np.load(ART/'nov27_conditional_party_allocation/aligned.npz') as party:
        for archive in (bank,party):
            np.testing.assert_array_equal(archive['passenger'],ids)
            np.testing.assert_array_equal(archive['y'],y)
        for tag,c in [('random','random'),('contiguous','ordered')]:
            flag = final_decision(native,bank[tag+'_scores'],ordinary,party[c+'_supported_increment'])
            np.testing.assert_array_equal((native^flag)[n:],stored.Transported)
            actions = dict(original_file=(native^flag)!=inc, transfer_only=flag & (native==inc))
            def measure(m,act):
                q = m & act[:n]
                return dict(fixed=int((q & (inc[:n]!=y)).sum()),harmed=int((q & (inc[:n]==y)).sum()))
            results[tag] = {action:dict(all=measure(known,v),later=measure(later,v),
                                  unresolved=measure(known & area[:n],v),test=int(v[n:].sum()),
                                  test_unresolved=int((v[n:] & area[n:]).sum())) for action,v in actions.items()}
    return results


def pending_inventory():
    # A file may have been scored under another proposal name. Compare the bytes before declaring it unscored.
    scored = {r['file_sha256'] for path in REPORTS.glob('*/online_attempts/*.json')
              if (r := read(path)).get('evaluation',{}).get('Status')=='COMPLETE'}
    official_current, _, _, _, _ = official('proposal_n30_receipt_and_consensus_review')
    with np.load(ART/'dec01_overlap_manifest_error_repairs/aligned.npz') as cache:
        train_rows = len(cache['y'])
        ids = cache['ids'][train_rows:]
        parent = cache['parent'][train_rows:]
        area = cache['uncovered'][train_rows:]
    np.testing.assert_array_equal(ids,official_current.PassengerId)
    np.testing.assert_array_equal(parent,official_current.Transported)
    inventory = []
    for path in sorted(REPORTS.glob('proposal_*/manifest.json')):
        manifest = read(path)
        name = path.parent.name
        csv = ART/name/'submission.csv'
        if manifest.get('sha256') in scored or not csv.is_file():
            continue
        assert hashlib.sha256(csv.read_bytes()).hexdigest()==manifest['sha256']
        candidate = pd.read_csv(csv)
        np.testing.assert_array_equal(candidate.PassengerId,ids)
        candidate = candidate.Transported.to_numpy()
        row = dict(name=name, differences_from_current=int((candidate!=parent).sum()),
                   differences_in_uncovered=int(((candidate!=parent)&area).sum()))
        declared = list(manifest.get('parents',{}))
        if len(declared)==1:
            native = pd.read_csv(ART/declared[0]/'submission.csv')
            np.testing.assert_array_equal(native.PassengerId,ids)
            native = native.Transported.to_numpy()
            added = (candidate!=native) & (native==parent)
            row.update(native_parent=declared[0], additional_edits_after_rebase=int(added.sum()),
                       additional_in_uncovered=int((added&area).sum()))
        inventory.append(row)
    return sorted(inventory,key=lambda r:r['differences_from_current'])


def run():
    records = []
    older = read(STUDY/'audit_local_public_agreement_d01.json')
    check = {x['name']:x for x in older['rows']}
    known = read(STUDY/'nov28_same_parent_local_public.json')['known_rows']
    assert known==8532
    for name,(parent,cases,unseen,source,expected_edits) in evidence().items():
        x,sha,ref,score,day = official(name)
        b,baseline_sha,_,bs,baseline_day = official(parent)
        assert baseline_day <= day
        assert read(REPORTS/name/'manifest.json')['parents'][parent] == baseline_sha
        np.testing.assert_array_equal(x.PassengerId,b.PassengerId)
        changed = int((x.Transported!=b.Transported).sum())
        if expected_edits is not None:
            assert changed == expected_edits, (name,changed,expected_edits)
        delta = round(100*(score-bs),3)
        net = cases['fixed']-cases['harmed']
        fresh_net = unseen['fixed']-unseen['harmed']
        if name in check:
            assert check[name]['local_net']==dict(all=net,later=fresh_net),name
        records.append(dict(name=name,parent=parent,source=source,ref=ref,day=day,sha256=sha,
                baseline_score=bs,score=score,public_gain_pp=delta,changed=changed,
                whole_cohort=cases,whole_net=net,previously_unseen_bookings=unseen,
                previously_unseen_net=fresh_net,local_precision=cases['fixed']/sum(cases.values())))
    records.sort(key=lambda r:int(r['ref']))
    counts = pd.Series([r['day'] for r in records]).value_counts()
    assert sorted(counts.tolist())==[2,10,10,10,10] and len(records)==42
    # Verify no missing completed release in range as of the last archived receipt.
    refs = {r['ref'] for r in records}
    official_range = set()
    for path in REPORTS.glob('*/online_attempts/*.json'):
        r = read(path)
        if r.get('evaluation',{}).get('Status')=='COMPLETE' and records[0]['ref']<=str(r.get('submission_ref'))<=records[-1]['ref']:
            official_range.add(str(r['submission_ref']))
    assert refs==official_range
    def summary(rows):
        return dict(versions=len(rows),up=sum(r['public_gain_pp']>0 for r in rows),
                    flat=sum(r['public_gain_pp']==0 for r in rows),down=sum(r['public_gain_pp']<0 for r in rows),
                    median_pp=float(np.median([r['public_gain_pp'] for r in rows])))
    x = np.array([[r['whole_net'],r['local_precision'],r['previously_unseen_net'],np.log1p(r['changed'])] for r in records])
    delta = np.array([r['public_gain_pp'] for r in records])
    days = np.array([r['day'] for r in records])
    # This single four-feature model is fixed for every evaluation day; use earlier calendar days only.
    evaluations = {}
    for day in sorted(set(days))[1:]:
        t = days<day
        q = days==day
        scaler = StandardScaler().fit(x[t])
        model = Ridge(alpha=8).fit(scaler.transform(x[t]),delta[t])
        prediction = model.predict(scaler.transform(x[q]))
        evaluations[day] = dict(rows=int(q.sum()),up_forecasts=int((prediction>0).sum()),
                      true_up=int((delta[q]>0).sum()),hits=int(((prediction>0)&(delta[q]>0)).sum()),
                      mean_abs_error_pp=float(np.abs(delta[q]-prediction).mean()),
                      flat_forecast_mae_pp=float(np.abs(delta[q]).mean()),
                      forecasts=[dict(ref=r['ref'],expected_pp=round(float(p),4),actual_pp=r['public_gain_pp'])
                                 for r,p in zip((r for r in records if r['day']==day),prediction,strict=True)])
    result = dict(records=records,summary=summary(records),by_day={d:summary([r for r in records if r['day']==d]) for d in sorted(set(days))},
            local_up=summary([r for r in records if r['whole_net']>0]),local_and_fresh_up=summary([r for r in records if r['whole_net']>0 and r['previously_unseen_net']>0]),
            by_test_coverage={key:summary([r for r in records if low<=r['changed']<high]) for key,low,high in [('1_to_19',1,20),('20_to_49',20,50),('50_and_more',50,10000)]},
            association={key:float(spearmanr(x[:,i],delta).statistic) for i,key in enumerate(('whole_net','local_precision','fresh_net','test_changes'))},
            chronological_forecasts=evaluations,unscored_csvs=pending_inventory(),
            broad_unsubmitted_transfer=test_pending_booking_allocation(),
            method='All 42 consecutive scored releases in the receipt interval. Compare each with the declared decision parent, '
                   'verify both official CSV hashes and recompute target edit counts. Use aggregate public scores only. '
                   'Random or original partition reported for the deployed rule, all 8,532 comparable passengers, plus the 1,033 '
                   'in previously unseen orders where available. Absolute error and correlations are descriptive: repeated '
                   'passengers, related candidate families, varying parent strength and sequentially selected submissions. '
                   'The historical walk-forward simulation was designed retrospectively. No inference of per-person public labels.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['summary'],result['local_and_fresh_up'],result['by_test_coverage'],result['association'])
    print([(r['name'],r['whole_cohort'],r['previously_unseen_net'],r['changed'],r['public_gain_pp']) for r in records if r['public_gain_pp']>0])


if __name__=='__main__':
    run()
