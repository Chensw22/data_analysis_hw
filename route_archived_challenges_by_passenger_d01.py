"""Check all ten Nov 30 scored forecasts and route their active proposals with held-booking labels."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_next_primary_candidate_n30 import official_files
from cabin_basket_champion_n29 import source
from export_broad_cabin_placebo_check_n30 import proposals
from export_mixed_service_identity_evidence_n30 import selection, paired_order_uncertainty
from export_persistent_cabin_and_pair_evidence_n30 import parts
from export_receipt_and_consensus_review_n30 import NAME as FIFTH
from five_scored_releases_d01 import load as current_release
from replay_combined_cabin_evidence_n30 import edits as solo_multi
from replicate_common_manifest_twins_n30 import policies
from replicate_paid_age_stage_corrections_n30 import change as paid_age
from replicate_unbilled_age_reversals_n30 import votes as zero_age
from three_tied_releases_n30 import data
from verify_missing_age_distribution_n29 import edit as missing_age
from verify_zero_receipt_density_n29 import sha256, validate_submission

OUT=ART/'dec01_route_archived_challenges_by_passenger'
REPORT=ROOT/'reports/nov23_matched_learning_curve/route_archived_challenges_by_passenger_d01.json'
EXPORT='proposal_d01_route_archived_challenges_by_passenger'
REFS=('59135741','59135974','59136979','59137635','59138979','59139697','59140581','59142273','59142738','59142971')


def names_for_day():
    lookup={}
    for path in (ROOT/'reports').glob('*/online_attempts/*.json'):
        info=json.loads(path.read_text())
        if str(info['submission_ref']) in REFS:
            lookup[str(info['submission_ref'])]=path.parents[1].name
    assert set(lookup)==set(REFS)
    return lookup


def run():
    lookup=names_for_day()
    ids,y,current,known,later,five,hard=current_release();n=len(y)
    frame,old_y,_,original_ids,folds,conf,base,_,solo,same=data()
    np.testing.assert_array_equal(original_ids,ids);np.testing.assert_array_equal(old_y,y)
    idx=pd.Index(ids);order=np.array([s[:4] for s in ids]);first=base['random']
    def aligned(folder):
        with np.load(ART/folder/'aligned.npz') as p:
            np.testing.assert_array_equal(p['ids'],ids)
            if 'y' in p: np.testing.assert_array_equal(p['y'],y)
            return {k:p[k] for k in p}
    def panel(folder,tag,fields):
        tensors={}
        for k in range(8):
            with np.load(ART/folder/f'{tag}_{k}.npz') as p:
                q=idx.get_indexer(p['ids']);assert (q>=0).all()
                t=p['t'];assert not np.isin(order[q],order[t]).any()
                np.testing.assert_array_equal(p['labels'],y[t])
                for field in fields:
                    arr=p[field];out=tensors.setdefault(field,np.full((len(ids),*arr.shape[1:]),np.nan))
                    assert np.isnan(out[q]).all()
                    out[q]=arr
        return tensors
    def tested(ref,native,flag):
        proposed=native^flag
        raw=source(lookup[ref],frame.iloc[n:])[1]
        np.testing.assert_array_equal(proposed[n:],raw)
        np.testing.assert_array_equal(native[n:]^raw,flag[n:])
        return proposed,flag&(native==current)
    z=aligned('nov30_release_and_protocol_disagreement');fourth=z['reference']
    later_mask=known&later;early=known&~later
    assert not np.isin(order[:n][later_mask],order[:n][early]).any()
    selected={};actual={}
    def record(index,native,flag):
        ref=REFS[index-1]
        forecast, active=tested(ref,native,flag)
        actual[ref]=forecast
        selected[ref]=active
    z=aligned('nov29_marginalize_missing_registration')
    agree_two=~missing_age(z['random'],z['missing'],first)
    third=first^(agree_two&~same['random'])
    gold_third=source('proposal_n30_routed_consensus_age_receipt',frame.iloc[n:])[1]
    np.testing.assert_array_equal(third[n:],gold_third)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    available=frame.Age.notna().to_numpy()&same['random']&same['ordered']&(first==base['ordered'])
    scores=np.stack([panel('nov30_unbilled_age_recurrence',tag,['scores'])['scores'] for tag in ('random','ordered','31147')])
    with np.load(ART/lookup[REFS[0]]/'inputs.npz') as z: kind=str(z['kind']);need=int(z['votes'])
    record(1,first,(zero_age(scores,first,conf)[kind].sum(0)>=need)&available&~paid)
    z=aligned('nov27_outsider_directional')
    record(2,third,z['TabNet_retained_random']&(z['parent']==first)&same['random'])
    record(3,first,solo_multi(frame,y,ids,folds,base,solo,same)['random'])
    votes=[]
    for tag in ('random','ordered','31469','31517'):
        cur=panel('nov30_paid_age_stage_replication',tag,('a','r'))
        if tag in ('random','ordered'):
            for field,folder in [('a','nov30_learn_manifest_age_boundaries'),('r','nov30_spending_eligibility_by_life_stage')]:
                orig=panel(folder,tag,['scores'])['scores']
                cur[field][:n]=orig[:n]
        votes.append(paid_age(cur['a'],cur['r'],first,conf,available&paid))
    record(4,first,np.stack(votes).sum(0)>=2)
    record(5,first,first!=fourth)
    ret=[]
    for tag in ('random','ordered','extra'):
        ret.append(panel('nov30_integrate_service_assignments',tag,['scores'])['scores'][:,[2,5]])
    mixed=aligned('nov30_mixed_receipt_dissent_panel')
    hidden=aligned('nov30_replicate_hidden_service_choices')
    record(6,fourth,selection(dict(receipts=np.stack(ret),population=mixed['scope199'],
                                   hidden_votes=hidden['votes'],parent=fourth.astype(float))))
    cabin=aligned('nov30_replicate_spatial_partition_evidence');pairs=aligned('nov30_replicate_pairwise_reversals')
    fixed=parts(dict(cabin=cabin['votes'][:,:2],pair=pairs['votes'],scope=cabin['scope']))
    record(7,fourth,fixed[0]|fixed[1]);record(8,fourth,proposals(cabin['votes'][:,2]))
    twin=aligned('nov30_replicate_common_manifest_twins')
    record(9,fourth,policies(twin['votes'])['original_plus_both'])
    record(10,fourth,fourth!=current)
    assert np.array_equal(actual[REFS[-1]],current)
    more=aligned('nov30_audit_next_primary_candidate')
    for column in ['party_budget_control','direct_named_control_real_disputes_both_reconfirm']:
        selected[column]=more[column]&(current==fourth)
    more=aligned('dec01_replicate_independent_components')
    selected['receipt_components']=more['original_plus_both_unique_component']
    selected['cabin_layout']=aligned('dec01_booking_cabin_arrangements')['2_only_real_crosses']
    # All native proposals have an unambiguous side. An earlier file's unchanged rows do not undo
    # an unrelated edit already present in the fifth release.
    names=[k for k,v in selected.items() if v.any()]
    challenge=np.column_stack([selected[k] for k in names])
    active=challenge.any(1)
    categories=np.column_stack([paid,~solo,current,conf<np.log(1.5),five,hard,frame.HomePlanet.eq('Earth')])
    def design(interactions):
        if not interactions:
            return challenge.astype(float)
        return np.column_stack([challenge,categories,(challenge[:,:,None]*categories[:,None,:]).reshape(len(ids),-1)]).astype(float)
    def train(model,t):
        use=t&active[:n];rr=y[use]!=current[:n][use]
        return LogisticRegression(C=0.25,solver='lbfgs',max_iter=500).fit(model[:n][use],rr)
    def fit(model,t,q):
        clf=train(model,t)
        scores=np.full(len(q),np.nan);eligible=active[q]
        if eligible.any(): scores[eligible]=clf.decision_function(model[q[eligible]])
        return np.nan_to_num(scores,nan=-100.)>0
    def stats(changed):
        return {s:count(changed[:n],m,y!=current[:n]) for s,m in dict(all=known,earlier=early,later=later_mask,
                five_agree=known&five[:n],retained_errors=known&hard[:n],paying=known&paid[:n],no_payment=known&~paid[:n],
                individual_order=known&solo[:n],multi_passenger_order=known&~solo[:n]).items()}|dict(test=int(changed[n:].sum()))
    report=dict(official_distances={k:stats(v!=current) for k,v in actual.items()},
                active_challenges={k:stats(v) for k,v in selected.items()},results={},parent_sha256=None)
    files,receipts,missing=official_files(ids[n:]);assert not missing
    report['official_csvs_hashed']=len(files)
    parent_probability,parent,digest=source(FIFTH,frame.iloc[n:])
    report['parent_sha256']=digest
    assert np.array_equal(current[n:],parent)
    def duplicate(changed):
        cand=parent^changed[n:]
        raw=pd.DataFrame(dict(PassengerId=ids[n:],Transported=cand)).to_csv(index=False).encode()
        sha=hashlib.sha256(raw).hexdigest();nearest=sorted((int((cand!=other).sum()),ref) for ref,(other,_,_) in files.items())
        return dict(sha256=sha,already_scored=receipts.get(sha),nearest=nearest[:3])
    results={};early_models={};pool=np.arange(len(ids))
    all_votes={}
    for key,interactions in [('challenge_identity',False),('passenger_interactions',True)]:
        x=design(interactions)
        # The only deployable candidate is trained on the earlier bookings. Its score on later orders
        # is not used to choose coefficients, features or a probability threshold.
        train_earlier=fit(x,early,pool)
        settings={}
        for tag in ('random','ordered','30617'):
            with np.load(ART/'nov30_average_manifest_dependence_trees'/f'{tag}.npz') as p:
                np.testing.assert_array_equal(ids,p['ids']);fold=p['fold']
            oof=np.zeros(len(ids),bool)
            for k in range(8):
                t=early&(fold!=k);q=np.flatnonzero(early&(fold==k))
                assert not np.isin(order[q],order[:n][t]).any()
                oof[q]=fit(x,t,q)
            oof[:n][later_mask]=train_earlier[:n][later_mask];oof[n:]=train_earlier[n:]
            settings[tag]=stats(oof)
            all_votes[key+'_'+tag]=oof
        settings['file']=duplicate(train_earlier)
        results[key]=settings
        early_models[key]=train_earlier
    union=challenge.any(1)
    report['results']=results
    report['union']=stats(union)
    report['union_file']=duplicate(union)
    report['interactions_introduced_over_plain']=stats(all_votes['passenger_interactions_random']&~all_votes['challenge_identity_random'])
    nets=lambda v:v['fixed']-v['harmed']
    consistency={}
    for key,row in results.items():
        consistency[key]=(all(nets(row[tag]['earlier'])>0 for tag in ('random','ordered','30617'))
                          and nets(row['random']['later'])>0 and row['random']['test']>0
                          and row['file']['already_scored'] is None)
    # Select between two fixed mechanisms by early grouped validation only. The interaction policy
    # earns its larger feature set only if it outperforms the simpler model in every earlier split.
    earlier_wins=all(nets(results['passenger_interactions'][t]['earlier'])>
                     nets(results['challenge_identity'][t]['earlier']) for t in ('random','ordered','30617'))
    choice='passenger_interactions' if earlier_wins else 'challenge_identity'
    row=results[choice]
    proposed=consistency[choice]
    selected_early=early_models[choice]
    both=all_votes[choice+'_random']
    report['interval_random_early_plus_held_later']=paired_order_uncertainty(order[:n],known,both[:n],y!=current[:n])
    report['interval_later']=paired_order_uncertainty(order[:n],later_mask,both[:n],y!=current[:n])
    report['selected_scheme']=choice
    report['positive_and_unique']=consistency
    # Report test overlap against every complete Nov 30 file and the rolling Dec 1 submissions.
    today={}
    for f in (ROOT/'reports').glob('*/online_attempts/*.json'):
        receipt=json.loads(f.read_text())
        if receipt.get('started_at_utc','') >= '2026-12-01' and receipt.get('evaluation',{}).get('Status')=='COMPLETE':
            today[str(receipt['submission_ref'])]=receipt['file_sha256']
    old_test=np.stack([actual[k][n:]!=parent for k in REFS]).any(0)
    old_train=np.stack([actual[k]!=current for k in REFS]).any(0)
    per_file={}
    chosen_test=selected_early[n:]
    for k in [*REFS,*sorted(today)]:
        vector,sha,date=files[k];their=vector!=parent
        per_file[k]=dict(official_edits=int(their.sum()),both=int((their&chosen_test).sum()),
                         candidate_only=int((chosen_test&~their).sum()),official_only=int((their&~chosen_test).sum()),
                         different_labels=int((their^chosen_test).sum()),official_sha256=sha)
    assert np.array_equal(old_test,old_train[n:])
    report['selected_test_overlap']=per_file
    report['seen_in_any_yesterday']=stats(both&old_train)
    report['absent_from_all_yesterday']=stats(both&~old_train)
    known_today=np.stack([files[k][0]!=parent for k in today]).any(0) if today else np.zeros(len(parent),bool)
    report['test_new_to_yesterday_and_today']=int((chosen_test&~old_test&~known_today).sum())
    report['selected_mechanism_contributors']={k:stats(both&selected[k]) for k in names}
    report['intersection_vs_simple_union']={'test_selected':int(chosen_test.sum()),'test_available':int(union[n:].sum()),
        'early_and_late_cross_fitted_dropped':stats(union&~both)}
    report.update(exported=bool(proposed),method='Reconstruct every Nov 30 official forecast locally and validate its exact '
      'test CSV by passenger. Each active proposal is compared to the fifth scored parent only when it challenged its own '
      'native parent in the same direction. Add four independently sourced model mechanisms. Logistic selection is fitted '
      'only on earlier known bookings receiving an objection. Hold the later bookings out of all router training. Test three '
      'eight-fold complete-order outer splits on earlier data and freeze full earlier-trained router for later/test. '
      'Historical base rule construction used some of these labels previously, so the holdout is clean for this selector only. '
      'Public scores do not rank or fit the models. Fixed L2 logistic regularization C=.25, fixed threshold .5, same for '
      'identity and interaction models; missing probability on inactive rows means retain fifth prediction.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=current,names=np.array(names),votes=challenge,early=early,
                        known=known,later=later_mask,selected=selected_early,**all_votes)
    if proposed:
        path=ART/EXPORT;path.mkdir(exist_ok=True)
        packet=path/'inputs.npz'
        x=design(choice=='passenger_interactions')
        fitted=train(x,early)
        np.savez_compressed(packet,ids=ids[n:],parent=parent_probability,votes=challenge[n:],
                            features=x[n:],coefficient=fitted.coef_[0],intercept=fitted.intercept_,
                            challenge_names=np.array(names),scheme=choice)
        with np.load(packet) as p:
            prediction=replay(p)
        hard_prediction=prediction>=.5
        np.testing.assert_array_equal(hard_prediction,parent^selected_early[n:])
        with np.load(packet) as p:
            reloaded=replay(p)
        np.testing.assert_array_equal(reloaded,prediction)
        pd.DataFrame(dict(PassengerId=ids[n:],Transported=hard_prediction)).to_csv(path/'submission.csv',index=False)
        pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=reloaded)).to_csv(
            path/'test_probabilities.csv',index=False)
        checked=validate_submission(path/'submission.csv',ROOT/'data/raw/test.csv')
        assert checked['sha256']==row['file']['sha256']
        train_rows=early&active[:n]
        for folder in [path,ROOT/'reports'/EXPORT]:
            folder.mkdir(exist_ok=True)
            (folder/'manifest.json').write_text(json.dumps(dict(**checked,version=EXPORT.removeprefix('proposal_'),
                parents={FIFTH:digest},model_sha256=sha256(packet),changed=row['random']['test'],
                training_rows=n,router_training_passengers=int(train_rows.sum()),router_training_orders=int(len(np.unique(order[:n][train_rows]))),
                router_training_data_sha256=hashlib.sha256(pd.DataFrame(dict(id=ids[:n][train_rows],
                    parent=current[:n][train_rows],target=y[train_rows])).to_csv(index=False).encode()).hexdigest(),
                reload_difference=0),indent=2)+'\n')
            (folder/'selection.json').write_text(json.dumps(dict(version=EXPORT.removeprefix('proposal_'),method=choice,holdout=row['random']['later'],
                validation={t:row[t] for t in ('random','ordered','30617')},order_bootstrap=report['interval_random_early_plus_held_later'],
                selected_test_overlap=per_file,test_new_to_yesterday_and_today=report['test_new_to_yesterday_and_today'],
                sha256=checked['sha256'],description='Fit on earlier order challenges only. Earlier validation favors '
                    'the simpler selector in two of three splits. Some contributions were independently scored already. '
                    'Historical model design reused these labels, so the early and later changes describe router generalization only.'),indent=2)+'\n')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({key:(v['random']['all'],v['random']['later'],v['random']['test']) for key,v in results.items()},'export',proposed,flush=True)


def replay(packet):
    odds=packet['features']@packet['coefficient']+packet['intercept'][0]
    change=packet['votes'].any(1)&(odds>0)
    p=packet['parent']
    return np.where(change,np.where(p==.5,np.nextafter(.5,0),1-p),p)


if __name__=='__main__':
    with threadpool_limits(1):run()
