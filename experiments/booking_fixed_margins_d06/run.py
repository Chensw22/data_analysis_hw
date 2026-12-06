"""Test reciprocal associations with fixed outcome and travel-party marginals."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_class_bridges_d06 import run as bridge
from experiments.booking_fixed_margins_d06 import joint as jp
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
OUT=ROOT/'artifacts/booking_fixed_margins_d06'
REPORT=ROOT/'reports'/OUT.name
EDGES=((0,1),(2,3),(0,2),(1,3))
SET={**SETTINGS, "thread_count":1}


def logits(x,t,q,positive):
    assert np.array_equal(np.unique(positive),[0,1])
    m=CatBoostClassifier(**SET)
    m.fit(x.iloc[t],positive.astype(int),cat_features=[c for c in x if c in CATEGORIES])
    np.testing.assert_array_equal(m.classes_,[0,1])
    return m.predict(x.iloc[q],prediction_type='RawFormulaVal',thread_count=1)


def edge(x,t,q,classes,a,b):
    keep=(classes==a)|(classes==b)
    return logits(x,t[keep],q,classes[keep]==b)


def probs(outcome,grouped,assoc,actual):
    table=jp.joint(expit(outcome),expit(grouped),assoc)
    allcond=table[...,1]/table.sum(axis=-1)
    return np.take_along_axis(allcond, np.broadcast_to(actual,(len(assoc),len(actual)))[...,None],axis=-1)[...,0]


def fold(tag,x,y,domain,group,ids):
    t,q=get_rows(tag)
    assert not np.intersect1d(group[t],group[q]).size
    cls=2*domain[t]+y[t]; perm=bridge.shuffle_bookings(x,group,y,t); shuffled=2*domain[t]+perm
    np.testing.assert_array_equal(np.bincount(shuffled),np.bincount(cls))
    orig=bridge.OUT/f'{tag}.npz'; path=OUT/f'{tag}.npz'; proto=sha256(REPORT/'protocol.json')
    if orig.is_file():
        with np.load(orig) as z:
            for k,v in (('t',t),('q',q),('ids',ids[q]),('train',ids[t]),('classes',cls),('protocol',sha256(bridge.PROTOCOL))):
                np.testing.assert_array_equal(z[k],v)
            # Stored nulls keep each query's own domain real. Recover the common shuffled labels used in the other domain.
            d=domain[t]; fake=z['fake_classes']; np.testing.assert_array_equal(fake[1-d,np.arange(len(t))],shuffled)
            original=z['true_edges'][[bridge.PAIRS.index(p) for p in EDGES]]
        source=sha256(orig)
        if tag!='full':
            ref=json.loads((bridge.REPORT/('alt.json' if tag.startswith('alt') else 'fold.json')).read_text())
            assert source==ref['files'][tag]
    else:
        assert tag=='full'
        original=np.stack([edge(x,t,q,cls,a,b) for a,b in EDGES])
        source="refitted_four_original_edges"
    if not path.is_file():
        target=logits(x,t,q,y[t])
        grouped=logits(x,t,q,domain[t])
        null=np.stack([edge(x,t,q,shuffled,a,b) for a,b in EDGES[2:]])
        direct=original[1]-original[0]; reverse=original[3]-original[2]; placebo=null[1]-null[0]
        association=np.stack((direct,(direct+reverse)/2,(direct+placebo)/2))
        p=probs(target,grouped,association,domain[q])
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,t=t,q=q,ids=ids[q],labels=y[t],domain=domain[q],train_domain=domain[t],
                            shuffled=shuffled%2,raw_edges=original,null_edges=null,logits_y=target,logits_d=grouped,
                            log_or=association,p=p,source=source,protocol=proto)
        tmp.replace(path)
    with np.load(path) as z:
        for k,v in (('t',t),('q',q),('ids',ids[q]),('labels',y[t]),('source',source),('protocol',proto),
                    ('shuffled',perm),('domain',domain[q]),('train_domain',domain[t]),('raw_edges',original)):
            np.testing.assert_array_equal(z[k],v)
        odds=z['raw_edges']; null=z['null_edges']; direct=odds[1]-odds[0]
        assoc=np.stack([direct,(direct+odds[3]-odds[2])/2,(direct+null[1]-null[0])/2])
        np.testing.assert_allclose(assoc,z['log_or'],rtol=0,atol=2e-15)
        p=probs(z['logits_y'],z['logits_d'],z['log_or'],domain[q])
        np.testing.assert_array_equal(z['p'],p)
        raw_direct=expit(np.where(domain[q],odds[1],odds[0]))
        margins=np.stack([expit(z['logits_y']),expit(z['logits_d'])])
    return q,p,raw_direct,margins,sha256(path)


def evaluate(prefix,data,center,known,late):
    x,y,domain,group,ids=data; n=len(y)
    native=np.full((3,n),np.nan); moved=np.full((3,n),np.nan)
    outcomes,domains,rawdirect=np.full((3,n),np.nan); split=np.full(n,-1); sources={}
    for k in (4,0,1,2,3):
        tag=f'{prefix}{k}'; q,p,prior,margins,sources[tag]=fold(tag,*data)
        np.testing.assert_array_equal(split[q],-1); split[q]=k
        ref=references(tag,ids,y,center)['four_model'] if prefix=='alt' else center[q]
        moved[0,q]=ref; moved[1:,q]=replay(ref,p[0],p[1:],.25,1e-7)
        native[:,q]=p; outcomes[q],domains[q]=margins; rawdirect[q]=prior
        print(tag,[(name,comparison(y[q],ref,moved[i,q])['net']) for i,name in ((1,'real'),(2,'sham'))],flush=True)
    kept=split>=0; np.testing.assert_array_equal(kept,np.ones_like(known) if prefix=='alt' else known)
    def scores(m):
        result={name:dict(native=comparison(y[m],native[0,m],native[i,m]),transfer=comparison(y[m],moved[0,m],moved[i,m]))
                for i,name in ((1,'real'),(2,'sham'))}
        result['raw_direct_to_fixed']=comparison(y[m],rawdirect[m],native[0,m])
        return result
    masks={'overall':kept,'later':late,'common_historical':known,'solo':kept&(domain[:n]==0),
           'grouped':kept&(domain[:n]==1),**{f'fold{k}':split==k for k in range(5)}}
    return dict(scores={k:scores(m) for k,m in masks.items()},files=sources,
                marginal_y_logloss=float(-np.mean(np.log(np.where(y[kept],outcomes[kept],1-outcomes[kept])))),
                marginal_d_logloss=float(-np.mean(np.log(np.where(domain[:n][kept],domains[kept],1-domains[kept])))))


def main():
    error=jp.checks()
    ids,y,members,known,late=load_members()
    x,truth,groups,roster=load_manifest();np.testing.assert_array_equal(ids,roster);np.testing.assert_array_equal(truth,y)
    d=(x.pop("BookingSize").to_numpy()>1).astype(int); assert len(x.columns)==14
    for c in CATEGORIES: x[c]=x[c].fillna("?").astype(str)
    data=(x,y,d,groups,ids); center=members.mean(0)
    hist,alt=(evaluate(pre,data,center,known,late) for pre in ('fold','alt'))
    def improved(r):
        s=r['scores']['overall'];return s['real']['transfer']['net']>max(0,s['sham']['transfer']['net'])
    native=hist['scores']['overall']['real']['native']
    gate=(improved(hist) and improved(alt) and hist['scores']['later']['real']['transfer']['net']>=0 and
          (native['net']>0 or native['after_log_loss']<native['before_log_loss']))
    result=dict(protocol=sha256(REPORT/'protocol.json'),synthetic_max_abs_error=error,historical=hist,
                repartitioned=alt,eligible=gate)
    if gate:
        q,p,_,_,fingerprint=fold('full',*data); np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
        pred=replay(center[q],p[0],p[1],.25,1e-7); result['full_sha256']=fingerprint
        dup=[]
        for path in (ROOT/'reports').glob('*/online_attempts/*.json'):
            receipt=json.loads(path.read_text()); csv=ROOT/'artifacts'/receipt['run']/'submission.csv'
            assert sha256(csv)==receipt['file_sha256']
            f=pd.read_csv(csv).set_index('PassengerId').loc[ids[q]]
            if np.array_equal(f.Transported,pred>=.5):dup.append(receipt['submission_ref'])
        result['duplicates']=dup; result['changes']=int(((pred>=.5)!=(center[q]>=.5)).sum())
        if not dup:
            archive=OUT/'prediction_packet.npz'
            np.savez_compressed(archive,ids=ids[q],parent=center[q],old=p[0],new=p[1],weight=.25,clip=1e-7)
            with np.load(archive) as z:
                np.testing.assert_array_equal(z['ids'],ids[q]);np.testing.assert_array_equal(replay(z['parent'],z['old'],z['new'],z['weight'],z['clip']),pred)
            csv=OUT/'submission.csv';pd.DataFrame(dict(PassengerId=ids[q],Transported=pred>=.5)).to_csv(csv,index=False)
            result['manifest']={**validate_submission(csv,ROOT/'data/official/test.csv'),'model_sha256':sha256(archive)}
            (REPORT/'manifest.json').write_text(json.dumps(result['manifest'],indent=2)+'\n')
    (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print("Eligible",gate,flush=True)


if __name__=='__main__':
    with threadpool_limits(1): main()
