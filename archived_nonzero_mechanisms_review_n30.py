"""Replay archived whole-population challenger decisions on rows where all three scored leaders agree."""
import json

import numpy as np
import pandas as pd

from audit_unsubmitted_branches_n27 import digest
from age_hazard_evidence_n29 import ART,ROOT,count
from three_tied_releases_n30 import data
from route_consensus_age_receipt_n30 import NAME as THIRD

REPORT=ROOT/'reports/nov23_matched_learning_curve/archived_nonzero_mechanisms_review_n30.json'


def run():
    f,y,g,ids,folds,_,first,masks,_,same=data();n=len(y)
    def load(name):
        with np.load(ART/name/'aligned.npz') as z:
            np.testing.assert_array_equal(z['ids' if 'ids' in z else 'passenger'],ids)
            np.testing.assert_array_equal(z['y'],y)
            if 'fold' in z:np.testing.assert_array_equal(z['fold'],folds['random'])
            return {k:z[k] for k in z}
    schemes={'random':'random','ordered':'contiguous'}
    directional=load('nov27_dissent_likelihood_transfer')
    direction={key:directional['first']^directional[mode+'_median'] for key,mode in schemes.items()}
    historical=load('nov27_outsider_directional')['parent']
    np.testing.assert_array_equal(historical[n:],direction['random'][n:])
    parents=['proposal_n29_cabin_basket_concordance','proposal_n29_missing_age_distribution',THIRD]
    gold=[]
    for name in parents:
        doc=pd.read_csv(ART/name/'submission.csv')
        np.testing.assert_array_equal(doc.PassengerId,ids[n:])
        gold.append(doc.Transported.to_numpy())
    agrees=(np.column_stack(gold)==gold[0][:,None]).all(1)
    np.testing.assert_array_equal(agrees,same['random'][n:])
    receipts={json.loads(p.read_text()).get('file_sha256') for p in (ROOT/'reports').glob('*/online_attempts/*.json')}
    audited={}
    # Source masks are original out-of-booking Boolean decisions, not thresholds
    # selected on today's labels. Check each against its original class polarity.
    sources={'nov27_outsider_directional':'arch', 'nov27_crossed_booking_bagging':'bag',
             'nov27_rank_passenger_mistakes':'dynamic','nov27_honest_passenger_routing':'dynamic',
             'nov27_historical_dissent_screen':'dynamic','nov27_unanimous_error_reach':'dynamic',
             'nov28_matched_dissent_pairs':'fixed','nov28_solo_party_contrasts':'fixed',
             'nov28_shared_manifest_spending_axes':'fixed'}
    for folder,kind in sources.items():
        z=load(folder)
        for key,first_flag in z.items():
            if first_flag.shape!=ids.shape or first_flag.dtype!=bool:continue
            if kind=='arch' and key.endswith('_random'):
                method=key[:-7];other_key=method+'_ordered'
            elif key.startswith('random_'):
                method=key[7:];other_key=('contiguous_' if kind=='dynamic' else 'ordered_')+method
            else:continue
            if other_key not in z or any(s in method for s in ['shuffl','placebo','control']):continue
            if kind=='bag' and not method.endswith('_joint'):continue
            rows={};file=None;stable=True
            for tag,old_flag in [('random',first_flag),('ordered',z[other_key])]:
                original=direction[tag] if kind=='dynamic' else (z['anchor'] if kind=='bag' else historical)
                parent=first[tag]
                # Applying only supported decisions to the latest official file
                # gives the same gain vs each winner on their common-decision set.
                act=old_flag&(parent==original)&same[tag]
                wrong=parent[:n]!=y
                scopes={k:m for k,m in masks[tag].items() if k in ['all','hard','new_orders']}
                rows[tag]=dict({k:count(act[:n],m,wrong) for k,m in scopes.items()},test=int(act[n:].sum()))
                candidate=gold[-1]^act[n:];sha=digest(ids[n:],candidate)
                if file is None:file=candidate
                else:stable=np.array_equal(file,candidate)
            audited[folder+'/'+method]=dict(splits=rows,identical_test=stable,test_sha=digest(ids[n:],file),scored=digest(ids[n:],file) in receipts,
                    test_distances=[int((file!=p).sum()) for p in gold])
    def net(a):return a['fixed']-a['harmed']
    best=[]
    for key,row in audited.items():
        a,b=row['splits'].values()
        if row['identical_test'] and not row['scored'] and a['test'] and min(net(a['all']),net(b['all']))>0:
            best.append((min(net(a['all']),net(b['all'])),a['test'],key))
    write=dict(protocol='Unchanged historic proposals restricted to matching original class and three-leader agreement; filed forecasts use the third scored release. Random and ordered refer to the archived protocol: some refit the adjudicator only, not their underlying experts. Same labels across folds.',parents=parents,official_hashes=len(receipts),models=audited,passing=sorted(best,reverse=True))
    REPORT.write_text(json.dumps(write,indent=2)+'\n')
    print(len(audited),sorted(best,reverse=True),flush=True)


if __name__=='__main__':run()
