"""Check whether conditional mark likelihoods can identify reliable objections in an independent order calibration."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from confirm_berth_and_booking_dependence_d01 import OUT as BLOCK
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from reconstruct_joint_manifest_marks_d01 import OUT as MARK

OUT=ART/'dec01_calibrate_joint_mark_support'
REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_joint_mark_support_d01.json'


def exchange(values, rows, category, margin, raw_risk, seed):
    result=values[rows].copy()
    rng=np.random.default_rng(seed)
    for c in np.unique(category[rows]):
        local=np.flatnonzero(category[rows]==c)
        s=rows[local]
        order=np.lexsort((rng.random(len(s)),raw_risk[s],np.digitize(margin[s],[.5,1,2,4])))
        for cell in np.array_split(local[order],max(1,len(s)//10)):
            if len(cell)>1:
                result[cell]=values[rows[np.roll(cell,rng.integers(1,len(cell)))]]
    return result


def run():
    ids,y,parent,known,later,_,_=load();n=len(y)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining=a['new']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin=a['conf']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    fees=f[FEES].gt(0).to_numpy()
    g=f.PassengerId.str[:4].to_numpy()
    ret=fees[:,[1,2]].any(1);per=fees[:,[0,3,4]].any(1)
    category=4*parent+2*ret+per
    sign=np.where(parent,-1.,1.)
    wrong=y!=parent[:n]
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    zones=dict(all=np.ones(len(ids),bool),remaining=remaining,zero=remaining&~ret&~per&parent,
               mixed=remaining&ret&per&~parent)
    def stats(use):
        return {s:dict(**count(use[:n],known&m[:n],wrong),later=count(use[:n],later&m[:n],wrong),
                        test=int((use[n:]&m[n:]).sum())) for s,m in zones.items()}
    OUT.mkdir(exist_ok=True)
    plans=[];record={};risks=[]
    for step,tag in enumerate(('d01-jmark-77317','d01-jmark-62927','contiguous')):
        with np.load(MARK/f'{tag}.npz') as a,np.load(BLOCK/f'{tag}.npz') as c:
            for data in [a,c]:np.testing.assert_array_equal(data['ids'],ids)
            np.testing.assert_array_equal(a['fold'],c['fold'])
            fold=a['fold']
            bill=a['bill']*sign[:,None]
            place=c['score']*sign[:,None]
        cal=allocation(g,tag+'calibration',3)
        basics=np.c_[parent,ret,per,margin.clip(0,7),np.log1p(margin),bill[:,0],bill[:,1:3],place[:,1],place[:,3:5]]
        change=np.c_[bill[:,3]-bill[:,2],place[:,2]-place[:,3],place[:,2]-place[:,4]]
        flags=np.c_[bill[:,3],place[:,2]]>0
        def add(base,z,idx):
            return np.c_[base,z,z*bill[idx,0,None],z*margin[idx,None].clip(0,5),z*(ret&per)[idx,None]]
        post=np.full((len(ids),3),np.nan)
        for k in range(5):
            for j in range(3):
                t=np.flatnonzero((fold==k)&(cal!=j)&early)
                q=np.flatnonzero((fold==k)&(cal==j))
                assert not np.isin(g[t],g[q]).any()
                base_t,base_q=basics[t],basics[q]
                tr=exchange(change,t,category,margin,bill[:,0],64319+k*6+2*j)
                qr=exchange(change,q,category,margin,bill[:,0],64320+k*6+2*j)
                rows=[(base_t,base_q),(add(base_t,change[t],t),add(base_q,change[q],q)),(add(base_t,tr,t),add(base_q,qr,q))]
                for col,(u,v) in enumerate(rows):
                    scale=StandardScaler().fit(u)
                    model=LogisticRegression(C=.10,max_iter=450).fit(scale.transform(u).clip(-6,6),wrong[t])
                    post[q,col]=model.predict_proba(scale.transform(v).clip(-6,6))[:,1]
        assert np.isfinite(post).all()
        base,true,fake=(post>.5).T
        actionable=flags.any(1)
        rules=dict(raw=actionable&base,real=actionable&true,matched_null=actionable&fake,
                   true_specific=actionable&true&~base&~fake,joined_both=flags.all(1)&true,
                   corroborated=actionable&true&base)
        risks.append(post);plans.append(rules)
        record[tag]={k:stats(v) for k,v in rules.items()}
        print(tag,record[tag]['true_specific']['remaining'],flush=True)
    scores=np.stack(risks)
    avg=scores.mean(0);quality={}
    for key,area in zones.items():
        quality[key]={}
        for sub,valid in dict(known=known,later=later).items():
            rows=area[:n]&valid
            quality[key][sub]=[dict(brier=float(brier_score_loss(wrong[rows],p[rows])),
                    auc=float(roc_auc_score(wrong[rows],p[rows])),logloss=float(log_loss(wrong[rows],p[rows]))) for p in avg[:n].T]
    repeat={p:np.stack([a[p] for a in plans]).sum(0)>=2 for p in plans[0]}
    result={k:stats(v) for k,v in repeat.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,remaining=remaining,scores=scores,**repeat)
    REPORT.write_text(json.dumps(dict(partitions=record,repeated=result,quality=quality,
         columns=['baseline','joint evidence','matched reshuffle'],
         method='Within each outer fold use separate early bookings for calibrating recorded errors. '
                'All generative predictions on calibration and query rows share the same underlying forest fit. '
                'Rotate the extra conditional likelihood evidence within parent sign and spending type, grouped '
                'by confidence and raw signed risk. The held-out submitted parent and analysis cohorts are historical.'),indent=2)+'\n')
    print(result,quality['remaining'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
