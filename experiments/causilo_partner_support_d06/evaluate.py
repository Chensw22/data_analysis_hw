"""Historical transductive support-selection pilot using frozen geometry and scored parent."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from catboost import CatBoostClassifier
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.causilo_partner_support_d06.geometry import ARMS,OUT,BASE,REPORT,PROTOCOL
from experiments.causilo_partner_support_d06.worker import WEIGHT
from experiments.catboost_single_missing_d03.run import SETTINGS,CATEGORIES
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

def read_native(tag,c,j,s,q,ids,y,plan):
    name=ARMS[j]
    cached=BASE/f'{tag}_cluster{c}.npz'
    if j==0 and tag=='fold4' and c==0:
        cached=BASE/'compare_cpu_to_mps_cluster0.npz'
    use_legacy=False
    if j==0 and cached.exists():
        with np.load(cached) as z:
            if 'device' in z and z['device'].item()=='cpu':
                np.testing.assert_array_equal(s,z['train'])
                np.testing.assert_array_equal(q,z['query'])
                original=z['p']
                use_legacy=True
    if use_legacy and not (tag=='fold4' and c==0):
        return original,dict(source=str(cached.relative_to(ROOT)),digest=sha256(cached),reused_cpu=True)
    file=OUT/f'{tag}_{c}_{name}.npz'
    if not file.exists():
        with (ROOT/'artifacts/causilo_regional_fit.lock').open('a') as slot:
            fcntl.flock(slot,fcntl.LOCK_EX)
            if not file.exists():
                subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'),'-Bu',str(Path(__file__).with_name('worker.py')),tag,str(c),name],check=True)
    with np.load(file) as z:
        for k,v in [('s',s),('q',q),('ids',ids[q]),('labels',y[s]),('plan',sha256(plan)),('members',4),('cap',2048),('device','cpu'),('weight',WEIGHT)]:
            np.testing.assert_array_equal(z[k],v)
        p=z['p'];metrics=dict(seconds=float(z['seconds']),rss_mib=float(z['rss_mib']))
    if use_legacy:
        delta=float(np.max(abs(p-original)))
        np.testing.assert_allclose(p,original,rtol=2e-4,atol=3e-5)
        np.testing.assert_array_equal(p>=.5,original>=.5)
        metrics.update(archive_max_error=delta,validated_cpu_reference=str(cached.relative_to(ROOT)),validated_cpu_sha256=sha256(cached))
        # Use the original same-device prediction after independently witnessing it.
        p=original
    return p,dict(source=str(file.relative_to(ROOT)),digest=sha256(file),reused_cpu=use_legacy,**metrics)


def scores(y,parent,p):
    return {name:dict(native=comparison(y,p[0],v),transfer=comparison(y,parent,replay(parent,p[0],v,.25,1e-7)))
            for name,v in zip(ARMS[1:],p[1:],strict=True)}


def fold(kind,tag,x,y,g,ids,parent):
    path=OUT/f'{tag}_plan.npz'
    with np.load(path) as z:
        q=z['q'];train=z['train'];route=z['routing'];matched=z['matched'];s=z['support']
        np.testing.assert_array_equal(z['ids'],ids[q]);assert z['protocol']==sha256(PROTOCOL)
    t,expect=get_rows(tag)
    np.testing.assert_array_equal(train,t);np.testing.assert_array_equal(q,expect)
    assert not np.isin(g[t],g[q]).any()
    dest=OUT/f'{kind}_{tag}.npz'
    if not dest.exists():
        p=np.full((3,len(q)),np.nan);sources=[]
        for c in range(6):
            pos=route==c;ask=q[pos]
            if not len(ask):continue
            for j,a in enumerate(s[c]):
                assert len(a)==2048 and np.isin(a,t).all()
                if j and not matched[pos].any():
                    p[j,pos]=p[0,pos]
                    continue
                if kind=='native':
                    val,src=read_native(tag,c,j,a,ask,ids,y,path)
                    sources.append(dict(region=c,arm=ARMS[j],**src))
                else:
                    clf=CatBoostClassifier(**(SETTINGS|dict(thread_count=1)))
                    clf.fit(x.iloc[a],y[a],cat_features=[k for k in x if k in CATEGORIES])
                    val=clf.predict_proba(x.iloc[ask],thread_count=1)[:,1]
                p[j,pos]=val
            p[1:,pos&~matched]=p[0,pos&~matched]
        assert np.isfinite(p).all()
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,p=p,q=q,ids=ids[q],t=t,labels=y[t],plan=sha256(path),sources=json.dumps(sources))
        tmp.replace(dest)
    with np.load(dest) as z:
        for key,v in [('q',q),('ids',ids[q]),('t',t),('labels',y[t]),('plan',sha256(path))]:np.testing.assert_array_equal(z[key],v)
        p=z['p'];sources=json.loads(z['sources'].item())
    np.testing.assert_array_equal(p[1,~matched],p[0,~matched]);np.testing.assert_array_equal(p[2,~matched],p[0,~matched])
    result=dict(all=scores(y[q],parent[q],p),matched=scores(y[q][matched],parent[q][matched],p[:,matched]),
                source=sha256(dest),resources=sources,covered=int(matched.sum()),n=len(q))
    print(kind,tag,[(a,result['all'][a]['native']['net'],result['all'][a]['transfer']['net']) for a in ARMS[1:]],flush=True)
    return q,p,result


def main(kind,tags):
    x,y,g,ids=load_manifest()
    for c in CATEGORIES:x[c]=x[c].fillna('?').astype(str)
    report=dict(kind=kind,protocol=sha256(PROTOCOL),reference='59446939')
    for prefix in ['fold','alt']:
        selected=[tag for tag in tags if tag.startswith(prefix)]
        if not selected:continue
        ii,yy,parent,known,late=load(alternate=prefix=='alt')
        np.testing.assert_array_equal(ids,ii);np.testing.assert_array_equal(y,yy)
        values=np.full((3,len(y)),np.nan);prefix_report={}
        for tag in selected:
            q,p,row=fold(kind,tag,x,y,g,ids,parent)
            assert np.isnan(values[:,q]).all()
            values[:,q]=p;prefix_report[tag]=row
            mask=np.isfinite(values[0])
            prefix_report['pooled']=scores(y[mask],parent[:len(y)][mask],values[:,mask])
            prefix_report['rows']=int(mask.sum());report[prefix]=prefix_report
            (REPORT/f'{kind}.json').write_text(json.dumps(report,indent=2)+'\n')
            if kind=='native' and tag=='fold4':
                nr,ns=(row['all'][a]['native'] for a in ARMS[1:])
                tr,ts=(row['all'][a]['transfer'] for a in ARMS[1:])
                native_gain=(nr['net']>max(0,ns['net']) or nr['after_log_loss']<min(nr['before_log_loss'],ns['after_log_loss']))
                transfer_gain=tr['net']>max(0,ts['net'])
                report['pilot_fold4_progress']=bool(native_gain or transfer_gain)
                (REPORT/f'{kind}.json').write_text(json.dumps(report,indent=2)+'\n')
                if not (native_gain or transfer_gain):return
    (REPORT/f'{kind}.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['proxy','native'])
    parser.add_argument('tags',nargs='+')
    args=parser.parse_args()
    with threadpool_limits(1):main(args.kind,args.tags)
