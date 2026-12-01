"""Transfer only the learned count or within-count evidence to the scored passenger forecasts."""
import json

import numpy as np
from scipy.special import expit, softmax

from age_hazard_evidence_n29 import ART, ROOT, count
from infer_outcomes_from_passenger_triples_d01 import OUT as SOURCE
from inventory_support_model_disagreements_d01 import OUT as PRIOR
from six_scored_releases_d01 import load

OUT = ART/'dec01_reconcile_triple_counts_with_incumbent'
REPORT = ROOT/'reports/nov23_matched_learning_curve/reconcile_triple_counts_with_incumbent_d01.json'
TAGS = ('trio-74279','trio-61927','contiguous')
STATES = ((np.arange(8)[:,None] >> np.arange(3)) & 1)
COUNTS = STATES.sum(1)


def independent_table(margin):
    return np.prod(np.where(STATES[None,:,:],margin[:,None,:],1-margin[:,None,:]),axis=2)


def run():
    ids,y,b,known,later,six,_=load()
    n=len(y)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        proxy=expit(np.where(b,1.,-1.)*a['conf'])
    with np.load(PRIOR/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet=six&~a['votes'].any(1)
    wrong=y!=b[:n]
    def score(v):
        return {s:count(v[:n],m,wrong) for s,m in dict(all=known,shared=known&six[:n],
            quiet=known&quiet[:n]).items()}|{'test':int(v[n:].sum())}
    results={}
    predictions=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(SOURCE/f'{tag}_triples.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            tri,direct,mass,unique=[a[k] for k in ('triples','direct','counts','unique')]
        occurrences=np.bincount(tri.ravel(),minlength=len(ids))
        independent=independent_table(direct)
        anchor=independent_table(proxy[tri].clip(.001,.999))
        native_count=np.column_stack([independent[:,COUNTS==k].sum(1) for k in range(4)])
        conditional=np.ones_like(independent)
        for i,state in enumerate(STATES):
            if state.sum()==1:
                conditional[:,i]=unique[:,np.argmax(state),0]
            if state.sum()==2:
                conditional[:,i]=unique[:,np.argmin(state),1]
        fixed=b[tri].sum(1)
        law=mass[:,COUNTS]*conditional
        np.testing.assert_allclose(law.sum(1),1.)
        count_ratio=mass[:,COUNTS]/native_count[:,COUNTS]
        assignment_ratio=conditional/(independent/native_count[:,COUNTS])
        adjusted={}
        for name,ratio in dict(count_only=count_ratio,assignment_only=assignment_ratio,
                    both=count_ratio*assignment_ratio).items():
            posterior=softmax(np.log(anchor)+np.log(ratio),axis=1)
            adjusted[name]=posterior@STATES
        adjusted['keep_predicted_count']=(conditional*(COUNTS==fixed[:,None]))@STATES
        adjusted['learned_counts_keep_ranking']=(mass[:,COUNTS]*anchor/np.column_stack(
            [anchor[:,COUNTS==k].sum(1) for k in range(4)])[:,COUNTS])@STATES
        flags={}
        scores={}
        for name,values in adjusted.items():
            p=np.bincount(tri.ravel(),weights=values.ravel(),minlength=len(ids))/np.maximum(1,occurrences)
            flags[name]=(occurrences>0)&((p>=.5)!=b)
            scores[name]=p
        predictions.append(flags)
        results[tag]={key:score(mask) for key,mask in flags.items()}
        results[tag]['count_accuracy']={key:float(np.mean((estimate==y[tri[tri[:,0]<n]].sum(1))))
            for key,estimate in dict(incumbent=fixed[tri[:,0]<n],learned=mass[tri[:,0]<n].argmax(1)).items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,**scores)
    stable={key:np.stack([p[key] for p in predictions]).sum(0)>=2 for key in predictions[0]}
    results['repeated']={key:score(mask) for key,mask in stable.items()}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Enumerate eight triple outcomes. Start with independent marginals anchored to the sixth public '
        'release and the historical absolute confidence proxy. Factor the supervised triple distribution '
        'relative to the matched individual predictor into transport-count odds and allocation odds; '
        'apply each correction separately and together. Compare fixing count to the incumbent and fixing '
        'the within-count ranking to the incumbent. All test inputs use passenger predictions only. '
        'Count accuracy averages overlapping triples; passenger repair tallies count each person once.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    run()
