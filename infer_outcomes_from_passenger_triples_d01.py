"""Infer transport from every three-person subparty, sharing a count and a unique-member model."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import softmax

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from inventory_support_model_disagreements_d01 import OUT as PRIOR
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART/'dec01_infer_outcomes_from_passenger_triples'
REPORT = ROOT/'reports/nov23_matched_learning_curve/infer_outcomes_from_passenger_triples_d01.json'


def run():
    ids,y,ref,known,later,six,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4].astype(int)
    size=groups.map(groups.value_counts()).to_numpy()
    tri=np.asarray([triple for members in frame.groupby(groups).indices.values() for triple in combinations(members,3)])
    assert np.array_equal((tri<n).all(1),(tri<n).any(1))
    personal=np.column_stack(matrices(frame)[:3])
    lo=personal[tri].min(1)
    hi=personal[tri].max(1)
    mean=personal[tri].mean(1)
    party=np.c_[size[tri[:,0]],mean,lo,hi]
    members=tri.ravel()
    local=np.column_stack([personal[members],np.repeat(party,3,axis=0)])
    denominator=(size[tri[:,0]]-1)*(size[tri[:,0]]-2)/2
    truth=np.zeros(len(ids),bool)
    truth[:n]=y
    total=truth[tri].sum(1)
    with np.load(PRIOR/'aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        quiet=six&~z['votes'].any(1)
    wrong=ref[:n]!=y
    def stats(flag):
        return {s:count(flag[:n],m,wrong) for s,m in dict(all=known,shared=known&six[:n],
                previously_unreached=known&quiet[:n]).items()} | {'test':int(flag[n:].sum())}
    result={}
    changing=[]
    OUT.mkdir(exist_ok=True)
    for tag in ('trio-74279','trio-61927','contiguous'):
        fold=groups.to_numpy()*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        part=fold[tri[:,0]]
        np.testing.assert_array_equal(np.repeat(part,3),fold[members])
        scores=np.zeros((len(ids),3))
        learned_counts=np.empty((len(tri),4))
        unique_member=np.empty((len(tri),3,2))
        direct_member=np.empty((len(tri),3))
        for k in range(4):
            t=np.flatnonzero((part!=k)&(tri[:,0]<n))
            q=np.flatnonzero(part==k)
            assert not np.isin(groups.iloc[tri[t,0]],groups.iloc[tri[q,0]]).any()
            mass=boost().fit(party[t],total[t],sample_weight=1/denominator[t]).predict_proba(party[q])
            np.testing.assert_allclose(mass.sum(1),1.)
            tq=(3*q[:,None]+np.arange(3)).ravel()
            tt=(3*t[:,None]+np.arange(3)).ravel()
            plain=boost().fit(local[tt],truth[members[tt]],sample_weight=np.repeat(1/denominator[t],3)
                              ).predict_proba(local[tq])[:,1].reshape(-1,3)
            unique=[]
            for count_value in (1,2):
                pool=t[total[t]==count_value]
                fields=(3*pool[:,None]+np.arange(3)).ravel()
                # Exactly one member transported (K=1) or exactly one stayed (K=2).
                target=truth[members[fields]]==(count_value==1)
                learner=boost().fit(local[fields],target,sample_weight=np.repeat(1/denominator[pool],3))
                ranking=learner.predict(local[tq],raw_score=True).reshape(-1,3)
                unique.append(softmax(ranking,axis=1))
            options=np.stack([np.zeros_like(plain),unique[0],1-unique[1],np.ones_like(plain)],axis=2)
            learned_counts[q]=mass
            unique_member[q]=np.stack(unique,axis=2)
            direct_member[q]=plain
            marginal=np.einsum('nrc,nc->nr',options,mass)
            np.testing.assert_allclose(marginal.sum(1),mass@np.arange(4),atol=1e-7)
            # Retrospective diagnostic only. No counts for unseen competition orders are available.
            oracle=np.take_along_axis(options,total[q,None,None],axis=2)[:,:,0]
            oracle[tri[q,0]>=n]=0.
            for j,values in enumerate((plain,marginal,oracle)):
                np.add.at(scores[:,j],tri[q].ravel(),(values/denominator[q,None]).ravel())
        active=size>=3
        scores[~active]=np.nan
        scores[n:,2]=np.nan
        p,structured,oracle=(scores>=.5).T
        change=active & (structured!=ref)
        unique_change=change & (p==ref)
        changing.append(unique_change)
        result[tag]=dict(direct=stats(change),count_specific=stats(unique_change),
                    correct_known=[int(((s[:n]==y)&known&active[:n]).sum()) for s in (p,structured,oracle)],
                    oracle_count_shared=count(active[:n]&(oracle[:n]!=ref[:n]),known&six[:n],wrong))
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores[:,:2],count_specific=unique_change)
        np.savez_compressed(OUT/f'{tag}_triples.npz',ids=ids,triples=tri,counts=learned_counts,
                            unique=unique_member,direct=direct_member)
    result['repeated_count_specific']=stats(np.stack(changing).sum(0)>=2)
    result['eligible']=stats(size>=3)
    REPORT.write_text(json.dumps(dict(reference=59194640,results=result,method=
        'Each size-3+ booking supplies all unordered triples. Predict the number transported (0..3) from '
        'symmetric triple features, then predict which unique traveler moved or stayed conditional on '
        'counts 1 or 2. Marginalize the count and average across all triples containing the focal passenger. '
        'Weights give every passenger equal total weight across triples. Native supervised control sees '
        'the same raw fields; oracle count is a labeled-only retrospective diagnostic.'
    ),indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
