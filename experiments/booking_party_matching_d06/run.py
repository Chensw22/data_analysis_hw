"""Cross-booking pair partners from non-outcome registry fields, evaluated in two order splits."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.booking_party_matching_d06.pairs import learn,manifest
from experiments.catboost_single_missing_d03.run import SETTINGS,CATEGORIES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/booking_party_matching_d06'
REPORT=ROOT/'reports'/OUT.name
MODES=('distance','real','sham')
CODE=Path(__file__).resolve()
RAW=ROOT/'artifacts/catboost_cabin_graph_d06'
def write(file,value):
    file.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')

def added():
    full,left,right,groups,order=manifest(ROOT)
    partners,info=learn(full,left,right)
    features={}
    miss=np.full(len(next(iter(full.values())).summary),np.nan)
    matched=np.isin(groups,list(partners['distance']))
    for k,links in partners.items():
        for g,h in links.items():
            assert links[h]==g and g!=h and (g-1)//64==(h-1)//64 and full[g].home==full[h].home and full[g].side==full[h].side
        features[k]=pd.DataFrame(np.array([full[links[g]].summary if g in links else miss for g in groups]),
            columns=['other_size','other_age','other_child','other_sleep','other_payer','other_room','other_food','other_shop','other_spa','other_vr'])
    info['matched_passengers']=int(matched.sum())
    info['test_matched']=int(matched[8693:].sum())
    idx=np.array(sorted(full))
    file=OUT/'pairs.npz'
    arrays=dict(booking=idx,**{k:np.array([links.get(i,-1) for i in idx]) for k,links in partners.items()})
    if not file.exists():
        np.savez_compressed(file,**arrays)
    with np.load(file) as z:
        for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)
    info['pairs_sha256']=sha256(file)
    write(REPORT/'auxiliary.json',info)
    print('auxiliary',info['auxiliary'],info['matched_passengers'],flush=True)
    return features,order,groups

def fit_fold(tag,x,views,ids,y,g,src):
    t,q=get_rows(tag)
    assert not np.intersect1d(g[t],g[q]).size
    t=t[np.argsort(ids[t],kind='stable')]
    pp=OUT/f'{tag}.npz'
    if not pp.exists():
        preds={}
        for k in MODES:
            frame=pd.concat((x,views[k]),axis=1)
            cats=[c for c in frame if c in CATEGORIES]
            train=Pool(frame.iloc[t],y[t],cat_features=cats,group_id=g[t],thread_count=1)
            model=CatBoostClassifier(**(SETTINGS|dict(thread_count=1)))
            model.fit(train)
            preds[k]=model.predict_proba(frame.iloc[q],thread_count=1)[:,1]
        tmp=pp.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,t=t,q=q,ids=ids[q],train_ids=ids[t],labels=y[t],src=src,**preds)
        tmp.replace(pp)
    with np.load(pp) as z:
        for k,a in (('t',t),('q',q),('ids',ids[q]),('train_ids',ids[t]),('labels',y[t]),('src',src)):
            np.testing.assert_array_equal(z[k],a)
        pred={k:z[k] for k in MODES}
    if tag!='full':
        with np.load(RAW/f'{tag}.npz') as cached:
            for k,a in (('t',t),('q',q),('ids',ids[q]),('labels',y[t])):np.testing.assert_array_equal(cached[k],a)
            pos=cached['arms'].tolist().index('raw')
            pred['raw']=cached['p'][pos]
    return q,pred,sha256(pp)

def counts(y,p,ref):
    return {b+'_vs_'+a:dict(native=comparison(y,p[a],p[b]),transfer=comparison(y,ref,replay(ref,p[a],p[b],.25,1e-7)))
            for a,b in (('distance','real'),('distance','sham'),('raw','distance'),('raw','real'),('raw','sham'))}

def main():
    xs,order,grp=added()
    x,y,g,ids=load_manifest()
    np.testing.assert_array_equal(ids,order)
    np.testing.assert_array_equal(g,grp)
    refid,labels,members,known,late=load_members()
    np.testing.assert_array_equal(refid,ids)
    np.testing.assert_array_equal(labels,y)
    center=members.mean(0)
    for c in CATEGORIES:x[c]=x[c].fillna('?').astype(str)
    src=[sha256(p) for p in (REPORT/'protocol.json',CODE,CODE.with_name('pairs.py'),OUT/'pairs.npz')]
    run=dict(protocol=src[0],link_packet=src[-1])
    for prefix,mask in (('fold',known),('alt',np.ones_like(known))):
        prob={k:np.full(len(y),np.nan) for k in ('raw',*MODES)}
        ref=np.full(len(y),np.nan)
        folds={}
        for k in (4,0,1,2,3):
            tag=f'{prefix}{k}'
            q,p,h=fit_fold(tag,x,xs,ids,y,g,src)
            assert np.isnan(ref[q]).all()
            ref[q]=references(tag,ids,y,center)['four_model'] if tag.startswith('alt') else center[q]
            for name,v in p.items():prob[name][q]=v
            folds[tag]=dict(packet=h,raw_packet=sha256(RAW/f'{tag}.npz'),metrics=counts(y[q],p,ref[q]))
            print(tag,[folds[tag]['metrics'][a+'_vs_distance']['transfer']['net'] for a in ('real','sham')],flush=True)
        np.testing.assert_array_equal(np.isfinite(ref),mask)
        run[prefix]=dict(folds=folds)
        for name,m in (('overall',mask),('later',late),('solo',mask & (x.BookingSize.to_numpy()[:len(y)]==1))):
            run[prefix][name]=counts(y[m],{a:p[m] for a,p in prob.items()},ref[m])
        write(REPORT/f'{prefix}.json',run[prefix])
    def ok(name):
        s=run[name]['overall']
        return s['real_vs_distance']['transfer']['net']>max(s['sham_vs_distance']['transfer']['net'],0)
    base=run['fold']['overall']['real_vs_distance']['native']
    run['eligible']=ok('fold') and ok('alt') and run['fold']['later']['real_vs_distance']['transfer']['net']>=0 and (base['net']>0 or base['after_log_loss']<base['before_log_loss'])
    if run['eligible']:
        q,p,h=fit_fold('full',x,xs,ids,y,g,src)
        official=pd.read_csv(ROOT/'data/official/test.csv',usecols=['PassengerId']).PassengerId
        np.testing.assert_array_equal(ids[q],official)
        score=replay(center[q],p['distance'],p['real'],.25,1e-7)
        csv=pd.DataFrame(dict(PassengerId=ids[q],Transported=score>=.5)).to_csv(index=False)
        digest=hashlib.sha256(csv.encode()).hexdigest()
        duplicates=[str(v.relative_to(ROOT)) for v in (ROOT/'artifacts').glob('*/submission.csv') if sha256(v)==digest]
        run['full']=dict(rows=len(q),digest=digest,duplicates=duplicates,packet=h)
        if not duplicates:freeze(ids[q],center[q],p['distance'],p['real'],score,run,version='rank_first_booking_party_matching',weight=.25)
    write(REPORT/'results.json',run)
    print('release',run['eligible'],flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        main()
