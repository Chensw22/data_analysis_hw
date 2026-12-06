"""Integrate independent CatBoost refits over four exact joint partner assignments."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_party_matching_d06 import run as original
from experiments.booking_party_matching_d06 import export_secondary as scored
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.partner_imputation_d06.draw import OUT,REPORT,PROTOCOL,SEEDS,rd
from experiments.partner_counterfactual_d06 import run as counter
from experiments.frozen_export_inventory_d06.audit import inventory,decisions
from experiments.causilo_regional_background_d04.run import freeze
from scored_partner_incumbent import load as strongest
from kaggle_workflow import sha256,validate_submission
TREES=(441,1597,4219,7919)
ARMS=('posterior','uniform','hard')
PACK=OUT/'rosters.npz'
RESULTS=REPORT/'results.json'

def data():
    full,_,_,g,ids=manifest(ROOT);x,y,group,ordered=original.load_manifest()
    np.testing.assert_array_equal(group,g);np.testing.assert_array_equal(ids,ordered)
    for name in original.CATEGORIES:x[name]=x[name].fillna('?').astype(str)
    assert sha256(PACK)==rd(REPORT/'rosters.json')['packet_sha256']
    arr=np.full((g.max()+2,10),np.nan)
    for i,v in full.items():arr[i]=v.summary
    with np.load(PACK) as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['groups'],g);np.testing.assert_array_equal(z['seeds'],SEEDS)
        assert z['protocol'].item()==sha256(PROTOCOL)
        b=z['booking'];pos=np.searchsorted(b,g)
        maps=np.concatenate((z['assignment'],np.tile(z['hard'],(1,4,1))),axis=0)
    tables=[]
    for groupmaps in maps:
        per_seed=[]
        for links in groupmaps:
            v=arr[links[pos]]
            assert np.isnan(v[links[pos]==-1]).all()
            per_seed.append(pd.concat((x,pd.DataFrame(v,columns=scored.NAMES)),axis=1))
        tables.append(per_seed)
    return y,g,ids,tables

def predict(table,t,q,y,g,seed):
    cats=[c for c in table if c in original.CATEGORIES]
    train=Pool(table.iloc[t],y[t],cat_features=cats,group_id=g[t],thread_count=1)
    model=CatBoostClassifier(**(original.SETTINGS|dict(thread_count=1,random_seed=seed)))
    model.fit(train)
    np.testing.assert_array_equal(model.classes_,[0,1])
    v=model.predict_proba(table.iloc[q],thread_count=1)[:,1]
    back=model.predict_proba(table.iloc[q[::-1][::127]],thread_count=1)[:,1]
    np.testing.assert_array_equal(v[::-1][::127],back)
    return v

def load_frozen_hard(tag,t,q,y,ids):
    file=counter.ART/f'{tag}.npz'
    info=rd(counter.REPORT/'results.json')
    expected=info['full_packet'] if tag=='full' else info[tag[:-1]]['files'][tag]
    assert sha256(file)==expected
    with np.load(file) as z:
        for k,w in (('ids',ids[q]),('q',q),('t',t),('labels',y[t]),('seeds',TREES[:3]),
                    ('protocol',sha256(counter.REPORT/'protocol.json')),('pairs',sha256(original.OUT/'pairs.npz'))):
            np.testing.assert_array_equal(z[k],w)
        return z['p'][:,1],expected

def get(tag,input_data):
    y,g,ids,tables=input_data
    t,q=original.get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
    assert not np.intersect1d(g[t],g[q]).size
    cache,source=load_frozen_hard(tag,t,q,y,ids)
    path=OUT/f'{tag}.npz'
    if not path.is_file():
        start=time.perf_counter()
        p=np.empty((3,4,len(q)))
        first=predict(tables[2][0],t,q,y,g,TREES[0])
        maxdiff=float(abs(first-cache[0]).max())
        reused=bool(np.array_equal(first,cache[0]))
        for k,seed in enumerate(TREES):
            p[0,k]=predict(tables[0][k],t,q,y,g,seed)
            p[1,k]=predict(tables[1][k],t,q,y,g,seed)
            if k==0:p[2,k]=first
            elif k<3 and reused:p[2,k]=cache[k]
            else:p[2,k]=predict(tables[2][k],t,q,y,g,seed)
        assert np.isfinite(p).all() and ((0<p)&(p<1)).all()
        elapsed=time.perf_counter()-start
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,t=t,q=q,ids=ids[q],train=ids[t],labels=y[t],p=p,arms=ARMS,seeds=TREES,draws=SEEDS,
                            protocol=sha256(PROTOCOL),hard_sha=source,rosters=sha256(PACK),reused_hard=reused,
                            hard_replay_error=maxdiff,elapsed=elapsed)
        tmp.replace(path)
        print(tag,len(t),len(q),round(elapsed,1),'reused matching hard tree fits:',reused,flush=True)
    with np.load(path) as z:
        for k,w in (('q',q),('t',t),('ids',ids[q]),('train',ids[t]),('labels',y[t]),('arms',ARMS),('seeds',TREES),('draws',SEEDS),
                    ('rosters',sha256(PACK)),('protocol',sha256(PROTOCOL)),('hard_sha',source)):np.testing.assert_array_equal(z[k],w)
        if z['reused_hard'].item():np.testing.assert_array_equal(z['p'][2,:3],cache)
        return q,z['p'],{'sha256':sha256(path),'hard_source':source,'raw_seed441_hard_diff':float(z['hard_replay_error']),
                         'historical_hard_refits_used':bool(z['reused_hard']),'seconds':float(z['elapsed'])}

def compute(y,p,champ,four):
    post,sham,hard=p.mean(1)
    pairs={'posterior_vs_hard':(hard,post),'uniform_vs_hard':(hard,sham),'posterior_vs_uniform':(sham,post)}
    d={name:{'native':original.comparison(y,a,b),'strong':original.comparison(y,champ,original.replay(champ,a,b,.25,1e-7)),
             'four':original.comparison(y,four,original.replay(four,a,b,.25,1e-7))} for name,(a,b) in pairs.items()}
    loo=[]
    for k in range(4):
        v=p[:,np.arange(4)!=k].mean(1)
        loo.append([original.comparison(y,champ,original.replay(champ,v[2],v[a],.25,1e-7))['net'] for a in (0,1)])
    return {'pair':d,'omit_draw_net_posterior_and_uniform':loo}

def test_packet(data,curr,center):
    y,g,ids,_=data;q,p,proof=get('full',data)
    hard_oof_source=scored.ART/'prediction_packet.npz'
    with np.load(hard_oof_source) as z:
        np.testing.assert_array_equal(z['ids'],ids[q])
        np.testing.assert_array_equal(z['new'],p[2,0])
        np.testing.assert_array_equal(original.replay(center[q],z['old'],z['new'],.25,1e-7),curr[q])
    a,u,h=p.mean(1);forecast=original.replay(curr[q],h,a,.25,1e-7)
    tmp=curr[q]/(1-curr[q])*(a/(1-a)/(h/(1-h)))**.25
    np.testing.assert_allclose(tmp/(1+tmp),forecast,rtol=0,atol=3e-15)
    csv=OUT/'full_replay.csv'
    if not csv.is_file():pd.DataFrame({'PassengerId':ids[q],'Transported':forecast>=.5}).to_csv(csv,index=False)
    m=validate_submission(csv,ROOT/'data/official/test.csv');np.testing.assert_array_equal(decisions(csv,ids[q]),forecast>=.5)
    src=OUT/'full_ensemble.npz'
    if not src.exists():np.savez_compressed(src,ids=ids[q],parent=curr[q],hard=h,posterior=a,uniform=u,forecast=forecast,protocol=sha256(PROTOCOL))
    with np.load(src) as z:np.testing.assert_array_equal(z['forecast'],original.replay(z['parent'],z['hard'],z['posterior'],.25,1e-7))
    record=REPORT/'full.json'
    if record.exists():
        out=rd(record);assert out['file']==m and out['ensemble_sha256']==sha256(src)
        return out
    _,candidates=inventory(ids[q],datetime.now(timezone.utc))
    hard_label=forecast>=.5;key=hashlib.sha256(hard_label.astype(np.uint8).tobytes()).hexdigest()
    local=[f.parent.name for f in (ROOT/'artifacts').glob('proposal_*/submission.csv') if np.array_equal(decisions(f,ids[q]),hard_label)]
    out=dict(file=m,full_fit=proof,ensemble_sha256=sha256(src),frozen_utc=datetime.now(timezone.utc).isoformat(),
             changed=int((hard_label!=(curr[q]>=.5)).sum()),receipt_matches=candidates.get(key,[]),local_matches=local)
    record.write_text(json.dumps(out,indent=2)+'\n')
    print('frozen',m,out['changed'],flush=True)
    return out

def evaluate(prefix,data,champ,center,known,late):
    y,g,ids,_=data
    p=np.full((3,4,len(y)),np.nan);ref=np.full(len(y),np.nan);folds={}
    for i in (4,0,1,2,3):
        tag=f'{prefix}{i}';q,v,proof=get(tag,data)
        assert not np.isfinite(ref[q]).any()
        refs=references(tag,ids,y,center);ref[q]=refs['scored' if prefix=='fold' else 'four_model']
        p[:,:,q]=v
        folds[tag]={'packet':proof,'metrics':compute(y[q],v,champ[q],ref[q])}
    mask=known if prefix=='fold' else np.ones(len(y),bool)
    np.testing.assert_array_equal(np.isfinite(ref),mask)
    return dict(folds=folds,overall=compute(y[mask],p[:,:,mask],champ[:len(y)][mask],ref[mask]),
                late=compute(y[late],p[:,:,late],champ[:len(y)][late],ref[late]))

def main():
    bundle=data();y,_,ids,_=bundle;ids2,y2,m,known,late=load_members();np.testing.assert_array_equal(ids,ids2);np.testing.assert_array_equal(y,y2)
    current=strongest()[2];center=m.mean(0)
    full=test_packet(bundle,current,center)
    if sys.argv[1:]==['full']:return
    results={}
    for label,prefix,champ in (('historical','fold',current),('alternate','alt',strongest(alternate=True)[2])):
        results[label]=evaluate(prefix,bundle,champ,center,known,late)
        (REPORT/f'{label}.json').write_text(json.dumps(results[label],indent=2)+'\n')
    gains=[results[l]['overall']['pair']['posterior_vs_hard']['strong']['net'] for l in ('historical','alternate')]
    sham=[results[l]['overall']['pair']['uniform_vs_hard']['strong']['net'] for l in ('historical','alternate')]
    lat=results['historical']['late']['pair']['posterior_vs_hard']['strong']['net']
    go=bool(min(gains)>=0 and max(gains)>0 and lat>=0 and sum(gains)>sum(sham) and full['changed'] and not full['receipt_matches'] and not full['local_matches'])
    results.update(protocol=sha256(PROTOCOL),full=full,eligible=go)
    RESULTS.write_text(json.dumps(results,indent=2)+'\n')
    if go:
        with np.load(OUT/'full_ensemble.npz') as z:
            freeze(z['ids'],z['parent'],z['hard'],z['posterior'],z['forecast'],
                   {'reference':'59446939','protocol':sha256(PROTOCOL),'historical_gain':gains[0],'alternate_gain':gains[1],
                    'uniform_gains':sham,'historical_late':lat,'study':'reports/partner_imputation_d06/results.json'},
                   version='rank_first_joint_partner_imputation',weight=.25,clip=1e-7)
    print('pooled',gains,'uniform',sham,'late',lat,'eligible',go,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):main()
