"""Measure the in-sample ceiling and held-order performance of finite challenger decision patterns."""
import json

import numpy as np

from age_hazard_evidence_n29 import ART,ROOT,count
from adjudicate_spatial_model_errors_d01 import OUT as META,TAGS
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from pool_aligned_spatial_and_weighted_models_d01 import OUT as POOL

OUT = ART/'dec01_measure_decision_pattern_headroom'
REPORT = ROOT/'reports/nov23_matched_learning_curve/measure_decision_pattern_headroom_d01.json'


def encode(decisions):
    return decisions.astype(np.int64) @ (1 << np.arange(decisions.shape[1]))


def upper_bound(code, mask, wrong):
    counts = np.bincount(code[mask])
    errors = np.bincount(code[mask],weights=wrong[mask],minlength=len(counts)).astype(int)
    net = 2*errors-counts
    change = net>0
    return dict(people=int(counts.sum()),errors=int(errors.sum()),patterns=int((counts>0).sum()),
               maximum_net_gain=int(net.clip(0).sum()),optimistic_correct=int(counts.sum()-errors.sum()+net.clip(0).sum()),
               singleton_gain=int((change&(counts==1)).sum()),saturated_mistakes=int(np.minimum(errors,counts-errors).sum()))


def run():
    ids,y,b,known,later,_,_ = load()
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        region=a['new']
    n=len(y)
    g=np.array([s[:4] for s in ids])
    wrong=y!=b[:n]
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    reports={}
    plans=[]
    signatures=[]
    for tag in TAGS:
        with np.load(POOL/f'{tag}.npz') as a,np.load(META/f'{tag}.npz') as z:
            for record in (a,z):
                np.testing.assert_array_equal(ids,record['ids'])
            np.testing.assert_array_equal(a['fold'],z['fold'])
            plain=a['plain']>0
            cand=a['candidate']>0
            fold=a['fold']
            meta=z['prob']>.5
        tables=dict(challengers=np.c_[b,cand], paired=np.c_[b,plain,cand], plus_review=np.c_[b,plain,cand,meta])
        masks=dict(all=known,remaining=known&region[:n])
        ceiling={label:{subset:upper_bound(encode(bits)[:n],scope,wrong) for subset,scope in masks.items()}
                 for label,bits in tables.items()}
        # Meta-reviewer itself used one half of this outer fold as labelled demonstrations.
        # For the conditional lookup use only peers scored by exactly the same TabICL reviewer.
        half=allocation(g,tag+'meta',2)
        inner=allocation(g,tag+'signature-evaluation',3)
        supported={}
        for name,bits in tables.items():
            codes=encode(bits)
            edits=np.zeros(len(ids),bool)
            for k in range(4):
                for h in range(2):
                    for j in range(3):
                        t=np.flatnonzero(early&(fold==k)&(half==h)&(inner!=j))
                        q=np.flatnonzero((fold==k)&(half==h)&(inner==j))
                        assert not np.isin(g[t],g[q]).any()
                        size=1<<bits.shape[1]
                        counts=np.bincount(codes[t],minlength=size)
                        errors=np.bincount(codes[t],weights=wrong[t],minlength=size)
                        prior=(wrong[t].sum()+1)/(len(t)+2)
                        edits[q]=(errors[codes[q]]+4*prior)>(counts[codes[q]]+4)/2
            supported[name]=edits
        plans.append(supported)
        signatures.append(tables)
        reports[tag]=dict(hindsight=ceiling)
    def total(flag):
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),
                    remaining=count(flag[:n],known&region[:n],wrong),test=int(flag[n:].sum()),
                    test_remaining=int((region[n:]&flag[n:]).sum()))
    for j,tag in enumerate(TAGS):
        reports[tag]['held']= {k:total(m) for k,m in plans[j].items()}
    majority={key:np.stack([plan[key] for plan in plans]).sum(0)>=2 for key in plans[0]}
    result={}
    for key in majority:
        bits=np.stack([p[key] for p in signatures]).sum(0)>=2
        codes=encode(bits)
        result[key]=dict(all=upper_bound(codes[:n],known,wrong),
                         remaining=upper_bound(codes[:n],known&region[:n],wrong),cross_fitted_lookup=total(majority[key]))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,**majority)
    REPORT.write_text(json.dumps(dict(partitions=reports,repeated_decision_ceiling=result,target_correct=int(.85*known.sum())+1,
          current_correct=int((known&~wrong).sum()),method='For each observed bit pattern including the incumbent '
          'direction, count wrong and correct decisions. An omniscient rule flipping whichever cells contain a '
          'strict majority of errors attains the finite-sample optimum for rules using only those bits. This '
          'uses the same labels to select and score cells, and does not bound continuous-score or raw-feature models. '
          'Separately learn correction rates from other earlier orders evaluated by identical component models '
          'and meta-reviewer; shrink by four pseudo-observations toward the partial training error rate.'),indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
