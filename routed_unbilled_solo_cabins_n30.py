"""Route unseen orders to the same training-size fit as validation for an unbilled solo cabin rule."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from adjusted_cabin_side_contrasts_n29 import design as side_design, fit as side_fit
from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import NAME as PARENT, source
from continuous_bill_constraints_n29 import features
from neighboring_cabin_manifest_n29 import neighborhood
from route_consensus_age_receipt_n30 import membership
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import validate_submission, sha256, write

SEED=30673
NAME='proposal_n30_routed_unbilled_solo_cabins'
OUT=ART/'nov30_routed_unbilled_solo_cabins'
REPORT=ROOT/'reports/nov23_matched_learning_curve/routed_unbilled_solo_cabins_n30.json'


def decision(signals, parent, eligible):
    own_side,placebo_side,adjacent,permuted,supported=signals.T
    toward=np.where(parent,-1.,1.)
    return eligible & (supported>0) & ((own_side-.5)*toward>0) & ((own_side-placebo_side)*toward>0) & (adjacent*toward>0) & ((adjacent-permuted)*toward>0)


def replay(packet):
    p=packet['parent']
    votes=np.stack([decision(s,p>=.5,packet['eligible']) for s in packet['signals']])
    changes=votes.sum(0)>=int(packet['minimum'])
    return np.where(changes,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,original,_,base,masks,solo,same=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    population=solo&~f[FEES].gt(0).any(axis=1).to_numpy()
    spatial_x,side,placebo,_=side_design(f)
    personal,_=features(f)
    near=np.c_[personal,neighborhood(f,False)]
    perm=np.c_[personal,neighborhood(f,True)]
    repl=np.full(n,-1)
    for k,(_,q) in enumerate(GroupKFold(8,shuffle=True,random_state=SEED).split(g,groups=groups[:n])):
        repl[q]=k
    signals={}; routed={}; fitted_sizes={}
    folds={**original,str(SEED):repl}
    OUT.mkdir(exist_ok=True)
    with np.load(ART/'nov29_adjusted_cabin_side_contrasts/aligned.npz') as old_side,np.load(ART/'nov29_neighboring_cabin_manifest/aligned.npz') as old_neighbor:
        for bank in [old_side,old_neighbor]:
            np.testing.assert_array_equal(bank['ids'],ids)
            np.testing.assert_array_equal(bank['y'],y)
        for tag,fold in folds.items():
            full=np.zeros((len(f),5))
            tf=membership(groups[n:],tag,groups[:n],fold)
            assignments=pd.DataFrame(dict(group=groups[n:],fold=tf))
            assert assignments.groupby('group').fold.nunique().max()==1
            routed[tag]=tf
            fitted_sizes[tag]=[]
            if tag in original:
                np.testing.assert_array_equal(old_side[tag+'_fold'],fold)
                s=old_side[tag]
                full[:n]=np.c_[s[:n,3],s[:n,6],old_neighbor[tag][:n,1:3],old_side[tag+'_details'][:n,0,1]]
            for k in range(8):
                t=np.flatnonzero(fold!=k)
                h=np.flatnonzero((fold==k)&population[:n])
                q=n+np.flatnonzero((tf==k)&population[n:])
                query=np.r_[h if tag not in original else h[:6],q]
                fitted_sizes[tag].append(len(t))
                assert not np.isin(groups[t],groups[query]).any()
                path=OUT/f'{tag}_{k}.npz'
                if not path.exists():
                    raw,extra=side_fit(spatial_x,side,placebo,y,groups,t,query,solo)
                    adjacent=tree().fit(near[t],y[t]).predict(near[query],raw_score=True)
                    sham=tree().fit(perm[t],y[t]).predict(perm[query],raw_score=True)
                    values=np.c_[raw[:,3],raw[:,6],adjacent,sham,extra[:,0,1]]
                    np.savez_compressed(path,t=t,labels=y[t],q=query,ids=ids[query],signals=values)
                with np.load(path) as z:
                    for key,val in [('t',t),('labels',y[t]),('q',query),('ids',ids[query])]:
                        np.testing.assert_array_equal(z[key],val)
                    values=z['signals']
                if tag in original:
                    np.testing.assert_allclose(full[query[:len(query)-len(q)]],values[:len(query)-len(q)],atol=1e-8,rtol=1e-8)
                full[query]=values
                print(tag,k,flush=True)
            signals[tag]=full
            print('completed',tag,flush=True)
    common=population&same['random']&same['ordered']&(base['random']==base['ordered'])
    official=base['random']
    wrong=official[:n]!=y
    votes=[];per={}
    for tag,s in signals.items():
        ref=tag if tag in original else 'random'
        act=decision(s,base[ref],population&same[ref])
        error=base[ref][:n]!=y
        per[tag]=dict(all=count(act[:n],masks[ref]['all'],error),new_orders=count(act[:n],masks[ref]['new_orders'],error),
             historic_consensus=count(act[:n],masks[ref]['hard'],error),test=int(act[n:].sum()))
        if tag in original:
            old=json.loads((ROOT/'reports/nov23_matched_learning_curve/unbilled_solo_counterevidence_n30.json').read_text())
            assert list(per[tag]['all'].values())==old['by_split'][tag]['neighbor_and_matched_side']['all']
        votes.append(decision(s,official,common))
    votes=np.stack(votes)
    compare={}
    for minimum in (1,2):
        flag=votes.sum(0)>=minimum
        def tally(test):
            return count(test[:n],masks['random']['all'],wrong)
        row=dict(all=tally(flag),historical_consensus=count(flag[:n],masks['random']['hard']&masks['ordered']['hard'],wrong),
                 new_orders=count(flag[:n],masks['random']['new_orders'],wrong),test=int(flag[n:].sum()),
                 accuracy=float(((official[:n]^flag[:n])==y)[masks['random']['all']].mean()),
                 omit={tag:tally(votes.sum(0)-votes[i]>=minimum) for i,tag in enumerate(signals)})
        compare[str(minimum)]=row
    net=lambda r:r['fixed']-r['harmed']
    positive=[k for k in (1,2) if compare[str(k)]['test']>0 and net(compare[str(k)]['all'])>0 and net(compare[str(k)]['new_orders'])>=0]
    initial=[k for k in positive if net(per[str(SEED)]['all'])>=0]
    passing=[k for k in positive if all(net(row)>0 for row in compare[str(k)]['omit'].values())]
    winner=max(passing,key=lambda k:(net(compare[str(k)]['all']),k),default=None)
    record=dict(parent=PARENT,replay='Assign each previously unseen booking to one of the eight historical-sized fits in each split. A stable hash assigns random-split test orders; training-fold order-number boundaries assign the contiguous split. Validation orders use their real OOF fold. Test order assignments were fixed without labels.',
        hypotheses='Two preregistered replication operators: at least one objection and at least two objections over three folds per traveler; each passenger is counted once. Only solo travelers with no positive charge, three agreeing leaders, and identical incumbent across both original local protocols are eligible for their paired comparison. The new seed retrains both components but uses the confirmed random incumbent.',
        sources='Local model computes neighboring cabin manifest, permuted comparison and transport score. The side model estimates a covariate-adjusted contrast between port and starboard, with a within-booking placebo. No labels from the test or from the query booking are used.',
        limitations='The two initial split results selected the mechanism. The new seed reuses the same labeled passengers, hence is not a new independent evaluation set.',
        initial_screen=dict(eligible=initial,criterion='Requiring the new single fit to be nonnegative rejected both operators. Its solo result was 8 fixed and 10 harmed.'),
        select='Both vote operators were specified before running. After results were visible, freeze a supported joint operator with positive deduplicated net and test coverage, nonnegative fresh-order net, and positive local net when any one vote source is removed. This is exploratory operator selection. It does not undo the negative single-seed result.',
        per_fit_train=fitted_sizes,partitions=per,operators=compare,selected=winner)
    write(REPORT,record)
    print('scores',per,compare,'selected',winner,flush=True)
    if winner is None:
        return
    p,hard,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(hard,official[n:])
    packet=dict(parent=p,ids=ids[n:],signals=np.stack([s[n:] for s in signals.values()]),
                eligible=common[n:],minimum=winner,fold_assignments=np.stack(list(routed.values())))
    expected=hard^(votes[:,n:].sum(axis=0)>=winner)
    dst=ART/NAME;dst.mkdir(exist_ok=True)
    model=dst/'inputs.npz';np.savez_compressed(model,**packet)
    probability=replay(packet)
    with np.load(model) as z:
        again=replay(z)
    np.testing.assert_array_equal(again,probability)
    np.testing.assert_array_equal(probability>=.5,expected)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=expected)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=probability,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        folder.mkdir(exist_ok=True)
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},
            changed=int((expected!=hard).sum()),model_sha256=sha256(model),reload_difference=0))
        write(folder/'selection.json',dict(version=version,minimum=winner,local=record,file_sha256=check['sha256']))
    print('frozen',check,flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
