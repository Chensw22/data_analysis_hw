"""Replay pending spatial, receipt, consensus, and group candidates against the actual fourth scored winner."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from export_broad_cabin_placebo_check_n30 import NAME as EIGHTH,PARENT,proposals
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from map_release_and_protocol_disagreement_n30 import OUT as DISPUTE
from replicate_price_shape_release_disputes_n30 import OUT as PRICE,SEEDS
from route_consensus_age_receipt_n30 import membership

REPORT=ROOT/'reports/nov23_matched_learning_curve/audit_next_primary_candidate_n30.json'
OUT=ART/'nov30_audit_next_primary_candidate'


def official_files(ids):
    files={};receipts={};missing=[]
    for path in sorted((ROOT/'reports').glob('*/online_attempts/*.json')):
        receipt=json.loads(path.read_text())
        evaluation=receipt.get('evaluation',{})
        if evaluation.get('Status')!='COMPLETE':continue
        sha=receipt['file_sha256'];ref=receipt['submission_ref']
        receipts[sha]=str(ref)
        csv=ART/path.parents[1].name/'submission.csv'
        if not csv.is_file() or hashlib.sha256(csv.read_bytes()).hexdigest()!=sha:
            missing.append(str(ref));continue
        frame=pd.read_csv(csv)
        np.testing.assert_array_equal(frame.PassengerId,ids)
        assert frame.Transported.dtype==bool
        files[str(ref)]=(frame.Transported.to_numpy(),sha,receipt.get('started_at_utc',''))
    return files,receipts,missing


def run():
    with np.load(DISPUTE/'aligned.npz') as z:
        ids,y,b,known,later=[z[k] for k in ['ids','y','reference','known','later']]
        quiet=z['historical_quiet'];dispute=z['release_disagreement'];local=z['only_one_protocol']|z['split_changed_reference']
    n=len(y);wrong=y!=b[:n]
    official,receipts,missing=official_files(ids[n:])
    parent_sha=json.loads((ROOT/'reports'/PARENT/'manifest.json').read_text())['sha256']
    parent_ref=receipts[parent_sha]
    np.testing.assert_array_equal(official[parent_ref][0],b[n:])
    eighth_sha=json.loads((ROOT/'reports'/EIGHTH/'manifest.json').read_text())['sha256']
    eighth_ref=receipts[eighth_sha]
    assert parent_ref=='59138979' and (known&(y==b[:n])).sum()==7127
    assert not local[n:].any()
    groups=np.array([s[:4] for s in ids])
    unique_orders=np.unique(groups[:n])
    lower=np.searchsorted(unique_orders,groups[:n])<len(unique_orders)//2
    def load(folder):
        z=np.load(ART/('nov30_'+folder)/'aligned.npz')
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        return z
    plans={}
    with load('replicate_spatial_partition_evidence') as z:
        v=z['votes'][:,2];major=v[:3].sum(0)>=2
        plans.update(spatial_primary=major,scored_spatial_23=proposals(v),spatial_all_extra=major&v[3:].all(0))
    np.testing.assert_array_equal(b[n:]^plans['scored_spatial_23'][n:],official[eighth_ref][0])
    with load('broad_repair_frontier') as z:
        for key in ['combined','low_confidence_vote','original_pairs']:
            plans['broad_'+key]=z['scope']&z[key]
    with load('learned_party_budget_balance') as z:
        plans['party_budget_control']=z['2_cross_control']
    with load('verify_proxy_policy_transfer') as z:
        plans['native_agrees_with_parent']=quiet&(z['native_both'].sum(0)>=2)
    with load('receipt_evidence_in_disputes') as z:
        np.testing.assert_array_equal(z['reference'],b)
        for name in ['occurrence_control','direct_share_control','direct_named_control']:
            settled=z['2_'+name]
            plans[name+'_real_disputes']=dispute&settled
            plans[name+'_transferable_outside']=settled&(quiet|dispute)
            plans[name+'_local_only']=settled&local
    fresh={'occurrence_control':[],'direct_share_control':[],'direct_named_control':[]}
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/p) for p in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,q) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(groups[:n],groups=groups[:n])):fold[q]=k
        af=np.r_[fold,membership(groups[n:],str(seed),groups[:n],fold)]
        scores=np.full((len(ids),8),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero((af==k)&paid)
            with np.load(PRICE/f'{seed}_{k}.npz') as z:
                for key,val in [('ids',ids[q]),('labels',y[t]),('t',t)]:np.testing.assert_array_equal(z[key],val)
                scores[q]=z['shape']
        assert np.isfinite(scores).all(1).tolist()==paid.tolist()
        for label,column in [('occurrence_control',3),('direct_share_control',0),('direct_named_control',1)]:
            fresh[label].append(paid&(scores[:,column]*np.where(b,-1.,1.)>0))
    for name,bank in fresh.items():
        for zone,z in [('real_disputes',dispute),('transferable_outside',quiet|dispute)]:
            primary=plans[name+'_'+zone]
            plans[name+'_'+zone+'_new_pair']=z&bank[0]&bank[1]
            plans[name+'_'+zone+'_both_reconfirm']=primary&bank[0]&bank[1]
    def tally(v):
        proposed=b[n:]^v[n:]
        binary=pd.DataFrame(dict(PassengerId=ids[n:],Transported=proposed)).to_csv(index=False).encode()
        digest=hashlib.sha256(binary).hexdigest()
        nearest=sorted((int((previous!=proposed).sum()),ref) for ref,(previous,_,_) in official.items())
        today=sorted([(ref,previous!=b[n:]) for ref,(previous,_,date) in official.items()
                      if date.startswith('2026-11-30')],key=lambda item:int(item[0]))
        return dict(all=count(v[:n],known,wrong),earlier=count(v[:n],known&~later,wrong),
                    later=count(v[:n],later,wrong),lower_booking_ids=count(v[:n],known&lower,wrong),
                    higher_booking_ids=count(v[:n],known&~lower,wrong),test=int(v[n:].sum()),
                    sha256=digest,exact_scored_ref=receipts.get(digest),
                    nearest_complete_files=nearest[:3],
                    edit_intersections_today={ref:int((mask&v[n:]).sum()) for ref,mask in today},
                    edit_union_today=int((np.any(np.array([mask for _,mask in today]),axis=0)&v[n:]).sum()),
                    paired=paired_order_uncertainty(groups[:n],known,v[:n],wrong))
    report=dict(parent_ref=parent_ref,parent_sha256=parent_sha,completed_receipt_hashes=len(receipts),
                local_scored_files_verified=len(official),missing_local_files=missing,results={name:tally(v) for name,v in plans.items()},
                method='Compare fixed existing votes to scored submission 59138979 by ID. Keep historical development '
                       'membership and booking-ID halves distinct. For receipt controls compare actual release disagreements '
                       'and public-servable quiet-plus-disagreement with protocol-only changes which cannot fire on test; '
                       'check actual serialized forecasts against scored hashes and compatible local scored vectors. Compare '
                       'control votes with two independent full refits previously computed for other receipt hypotheses. '
                       'No test label or outcome is inferred from public score changes.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,**plans)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    for k,v in report['results'].items():
        print(k,v['all'],v['later'],v['test'],v['exact_scored_ref'],v['edit_intersections_today'][eighth_ref],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
