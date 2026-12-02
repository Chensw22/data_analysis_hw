"""Check unmodified local Causilo's CPU/MPS agreement on reserved booking queries."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RELEASE=ROOT/'artifacts/causilo_d02'
OUT=ROOT/'reports/causilo_mps_probe_d02/results.json'


def worker(args):
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0,str(RELEASE/'packages'))
    from causilo import CausiloClassifier
    torch.set_num_threads(3)
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal is unavailable to this process')
    frame=pd.read_csv(ROOT/'data/official/train.csv',usecols=lambda k:k!='Name')
    y=frame.pop('Transported').to_numpy(int)
    test=pd.read_csv(ROOT/'data/official/test.csv',usecols=lambda k:k!='Name')
    frame=pd.concat([frame,test],ignore_index=True)
    group=frame.PassengerId.str[:4].astype(int)
    x=frame.drop(columns=['PassengerId','Cabin'])
    x[['Deck','CabinNumber','Side']]=frame.Cabin.str.split('/',expand=True)
    x['CabinNumber']=pd.to_numeric(x.CabinNumber)
    x['BookingSize']=frame.groupby(group).PassengerId.transform('size')
    x['TotalPaid']=x[['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']].sum(axis=1,min_count=5)
    for col in ['HomePlanet','Destination','Deck','Side','CryoSleep','VIP']:
        x[col]=x[col].astype('string')
    with np.load(ROOT/'artifacts/dec02_three_action_repair_policy/reserved-raw-80971_4_references.npz') as z:
        np.testing.assert_array_equal(z['ids'],frame.PassengerId)
        a,b=z['train'],z['query'];b=b[b<len(y)]
    rng=np.random.default_rng(441)
    train=rng.permutation(a)[:args.context]
    query=rng.permutation(b)[:args.queries]
    assert set(group.iloc[train]).isdisjoint(group.iloc[query])
    train_x,query_x=x.iloc[train],x.iloc[query]
    clf=CausiloClassifier(checkpoint_path=RELEASE/'model.safetensors',random_state=441,mode='light',
                          max_context=args.context,device=args.device,use_kv_cache=args.kv)
    def sync():
        if args.device=='mps':torch.mps.synchronize()
    def timer(fn):
        sync();start=time.monotonic();value=fn();sync()
        return value,time.monotonic()-start
    _,fit=timer(lambda:clf.fit(train_x,y[train]))
    p,first=timer(lambda:clf.predict_proba(query_x)[:,1])
    p2,repeat=timer(lambda:clf.predict_proba(query_x)[:,1])
    assert np.isfinite(p).all() and np.isfinite(p2).all()
    print(json.dumps(dict(device=args.device,torch=torch.__version__,context=len(train),queries=len(query),kv=args.kv,
                          seed=441,fit_s=fit,predict_s=first,repeated_predict_s=repeat,
                          repeat_max=float(abs(p-p2).max()),process_high_water_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2),
                          mps_driver_mib=torch.mps.driver_allocated_memory()/(1024**2) if args.device=='mps' else None,
                          train_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                          query_sha256=hashlib.sha256(query.tobytes()).hexdigest(),p=p.tolist())))


def driver():
    import numpy as np
    import base64
    pkg=RELEASE/'packages'
    with next(pkg.glob('causilo-*.dist-info/RECORD')).open() as stream:
        for name,digest,_ in csv.reader(stream):
            if name.startswith('causilo/') and digest:
                actual=base64.urlsafe_b64encode(hashlib.sha256((pkg/name).read_bytes()).digest()).decode().rstrip('=')
                assert actual==digest.partition('=')[2]
    report=dict(package='causilo 1.5.1, local Python source verified against wheel RECORD',model='1.5 classifier',runs=[],comparisons=[])
    OUT.parent.mkdir(exist_ok=True)
    predictions={}
    for ctx,q,kv in [(64,32,False),(512,64,False),(512,64,True),(2048,128,False)]:
        for device in ('cpu','mps'):
            cmd=[sys.executable,'-B',__file__,'--device',device,'--context',str(ctx),'--queries',str(q)]
            if kv:cmd+=['--kv']
            proc=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1',
                                 'PYTORCH_ENABLE_MPS_FALLBACK':'0'},timeout=180)
            if proc.returncode:
                report['error']=dict(device=device,context=ctx,kv=kv,returncode=proc.returncode,detail=proc.stderr[-2200:])
                OUT.write_text(json.dumps(report,indent=2)+'\n')
                print(report['error'],flush=True)
                return
            row=json.loads(proc.stdout.splitlines()[-1])
            p=np.array(row.pop('p'))
            report['runs'].append(row)
            predictions[(ctx,kv,device)]=p
            if device=='mps':
                cpu=report['runs'][-2]
                assert row['train_sha256']==cpu['train_sha256'] and row['query_sha256']==cpu['query_sha256']
                ref=predictions[(ctx,kv,'cpu')]
                diff=np.abs(p-ref)
                result=dict(context=ctx,queries=q,kv=kv,max_diff=float(diff.max()),mean_diff=float(diff.mean()),
                            threshold_disagreements={str(c):int(((p>=c)!=(ref>=c)).sum()) for c in (1/3,.5,2/3)})
                if kv:
                    result['mps_cache_vs_no_cache_max_diff']=float(abs(p-predictions[(ctx,False,device)]).max())
                report['comparisons'].append(result)
                print(result,flush=True)
            OUT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device')
    parser.add_argument('--context',type=int)
    parser.add_argument('--queries',type=int)
    parser.add_argument('--kv',action='store_true')
    a=parser.parse_args()
    if a.device:worker(a)
    else:driver()
