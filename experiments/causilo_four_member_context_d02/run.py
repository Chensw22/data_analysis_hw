"""Replace the one-member retrieval adjustment with a paired four-member adjustment."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_cluster_context_d02.run import distances,metrics,SEED,LIMIT,K,BANK,RELEASE,CausiloClassifier
from experiments.lightpfn_d02.run import load_manifest
from experiments.lightpfn_d02.combine_context_exports import VERSION as PARENT_VERSION
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load, load_cluster
from causilo.v1_5.data.context_sampling import sample_context_rows

ART=ROOT/'artifacts'
OLD=ART/'causilo_cluster_context_d02'
OUT=ART/'causilo_four_member_context_d02'
REPORT=ROOT/'reports/causilo_four_member_context_d02/results.json'
VERSION='rank_first_four_member_cluster_context'
NAME='proposal_'+VERSION
SINGLE='proposal_rank_first_cluster_context'
WEIGHT=.5
CLIP=1e-7


def replacement(top,cluster4,ordinary4,cluster1,ordinary1):
    odds=lambda p:logit(np.clip(p,CLIP,1-CLIP))
    return expit(odds(top)+WEIGHT*((odds(cluster4)-odds(ordinary4))-(odds(cluster1)-odds(ordinary1))))


def predict(train, query, path):
    if not path.exists():
        if len(query):
            with tempfile.NamedTemporaryFile(suffix='.npz') as plan:
                np.savez_compressed(plan,train=train,query=query)
                plan.flush()
                cmd=[sys.executable,'-B',str(Path(__file__).with_name('predict_worker.py')),plan.name,str(path)]
                if torch.backends.mps.is_available():
                    status=subprocess.run(cmd+['mps'])
                    if status.returncode!=0:
                        subprocess.run(cmd+['cpu'],check=True)
                else:
                    subprocess.run(cmd+['cpu'],check=True)
        else:
            np.savez_compressed(path,train=train,query=query,p=np.empty(0),device='cpu')
    with np.load(path) as z:
        np.testing.assert_array_equal(z['train'],train)
        np.testing.assert_array_equal(z['query'],query)
        p=z['p']
    assert np.isfinite(p).all()
    return p


def ordinary_sampling(train,y):
    draws=np.stack([train[sample_context_rows(len(train),LIMIT,seed=SEED,member_index=j,labels=y[train])] for j in range(4)])
    assert all(len(np.unique(a))==LIMIT for a in draws)
    return dict(union=len(np.unique(draws)),intersection_with_light_member0=[len(np.intersect1d(draws[0],a)) for a in draws],
                sha256_per_member=[hashlib.sha256(a.tobytes()).hexdigest() for a in draws],
                note='Same input order, seed, and member 0 index yield the same drawn rows as light; the remaining three members draw new rows. '
                     'When the input is exactly 2048 rows all four members use the whole context.')


def evaluate_fold(k, x, group, ids, y, current, known, later, folds, reserved, one, ordinary, conditional):
    n=len(y)
    query=np.flatnonzero(known & (folds[:n]==k))
    with np.load(BANK/f'reserved-raw-80971_{k}_references.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        train=z['train']
        np.testing.assert_array_equal(train,np.flatnonzero(~reserved[:n] & (folds[:n]!=k)))
        np.testing.assert_array_equal(query,np.intersect1d(z['query'],np.flatnonzero(known)))
        assert not np.isin(group[train],group[query]).any()
    ordinary[query]=predict(train,query,OUT/f'fold{k}_ordinary.npz')
    seen=np.zeros(n,bool)
    for c in range(K):
        with np.load(OLD/f'fold{k}_cluster{c}.npz') as z:
            selected,ask=z['selected'],z['ask']
            assert len(selected)==LIMIT and np.isin(selected,train).all() and not np.isin(group[selected],group[ask]).any()
            np.testing.assert_array_equal(z['p'],one['conditioned'][ask])
            assert not seen[ask].any()
            seen[ask]=True
            conditional[ask]=predict(selected,ask,OUT/f'fold{k}_cluster{c}.npz')
    np.testing.assert_array_equal(np.flatnonzero(seen),query)
    revised=replacement(current[:n],conditional,ordinary,one['conditioned'],one['original'])
    return revised,dict(sampling=ordinary_sampling(train,y),
                        four_cluster_vs_four_ordinary=metrics(y,ordinary,conditional,seen),
                        four_cluster_vs_single_cluster=metrics(y,one['conditioned'],conditional,seen),
                        four_ordinary_vs_single_ordinary=metrics(y,one['original'],ordinary,seen),
                        replacement_vs_59258194=metrics(y,current[:n],revised,seen))


def freeze(x,group,ids,y,current,result,*,version=VERSION,selection_notes=None):
    name="proposal_"+version
    n=len(y)
    train=np.arange(n);q=np.arange(n,len(ids));test_ids=ids[n:]
    assert (n,len(q))==(8693,4277) and not np.isin(group[train],group[q]).any()
    predecessor=ART/SINGLE/'prediction_packet.npz'
    old_manifest=json.loads((ROOT/'reports'/SINGLE/'manifest.json').read_text())
    assert sha256(predecessor)==old_manifest['model_sha256']
    d,assignment=distances(x,train,q)
    with np.load(predecessor) as z:
        np.testing.assert_array_equal(z['ids'],test_ids)
        np.testing.assert_array_equal(z['full_train_ids'],ids[:n])
        np.testing.assert_array_equal(z['query_cluster'],assignment)
        old_selections=z['context_train_indices']
        ordinary1,cluster1=z['original'],z['conditional']
    ordinary4=predict(train,q,OUT/'full_ordinary.npz')
    cluster4=np.full(len(q),np.nan)
    for c in range(K):
        positions=np.flatnonzero(assignment==c)
        selected=np.sort(train[np.argsort(d[:,c],kind='stable')[:LIMIT]])
        np.testing.assert_array_equal(old_selections[c],selected)
        cluster4[positions]=predict(selected,q[positions],OUT/f'full_cluster{c}.npz')
    parent=current[n:]
    p=replacement(parent,cluster4,ordinary4,cluster1,ordinary1)
    assert np.isfinite(p).all()
    folder=ART/name;rep=ROOT/'reports'/name
    for f in (folder,rep):f.mkdir(exist_ok=True)
    packet=folder/'prediction_packet.npz'
    if not packet.exists():
        np.savez_compressed(packet,ids=test_ids,parent=parent,cluster4=cluster4,ordinary4=ordinary4,cluster1=cluster1,
                            ordinary1=ordinary1,selected=old_selections,assignment=assignment,weight=WEIGHT,clip=CLIP)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z['ids'],test_ids)
        assert z['weight']==WEIGHT and z['clip']==CLIP
        p2=replacement(z['parent'],z['cluster4'],z['ordinary4'],z['cluster1'],z['ordinary1'])
    np.testing.assert_array_equal(p,p2)
    csv=folder/'submission.csv'
    pd.DataFrame(dict(PassengerId=test_ids,Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=test_ids,probability=p,reload_probability=p2)).to_csv(folder/'test_probabilities.csv',index=False)
    restored=pd.read_csv(folder/'test_probabilities.csv',float_precision='round_trip')
    np.testing.assert_array_equal(restored.PassengerId,test_ids)
    np.testing.assert_array_equal(restored.probability,p)
    np.testing.assert_array_equal(restored.reload_probability,p2)
    checked=validate_submission(csv,ROOT/'data/official/test.csv')
    dup=[f for f in (ROOT/'reports').glob('*/online_attempts/*.json') if json.loads(f.read_text()).get('file_sha256')==checked['sha256'] and f.parents[1].name!=name]
    changes=int(((p>=.5)!=(parent>=.5)).sum())
    m=dict(**checked,version=version,model_sha256=sha256(packet),training_rows=n,changed=changes,reload_difference=0,
           parent_submission_ref='59258194',single_packet_sha256=sha256(predecessor),
           parent_model_sha256=sha256(predecessor),validation_sha256=sha256(REPORT),
           weight_sha256=sha256(RELEASE/'model.safetensors'),script_sha256=sha256(Path(__file__)),worker_sha256=sha256(Path(__file__).with_name('predict_worker.py')))
    sel=dict(version=version,weight=WEIGHT,clip=CLIP,full_train_rows=n,full_train_orders=int(len(np.unique(group[train]))),
             formula=result['formula'],original_sampling=ordinary_sampling(train,y),test_cluster_sizes=np.bincount(assignment,minlength=K).tolist(),
             duplicate_receipts=list(map(str,dup)),validation=result['evaluated'],by_fold={k:v['replacement_vs_59258194'] for k,v in result['folds'].items()})
    if selection_notes is not None:
        sel.update(selection_notes)
    for f in (folder,rep):
        (f/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
        (f/'selection.json').write_text(json.dumps(sel,indent=2)+'\n')
    print(m,flush=True)


def run():
    OUT.mkdir(exist_ok=True);REPORT.parent.mkdir(exist_ok=True)
    x,y,group,ids=load_manifest()
    ids2,y2,current,known,later=load_cluster()
    alt_ids,alt_y,combined,alt_known,alt_later=load()
    for a,b in ((ids,alt_ids),(y,alt_y),(known,alt_known),(later,alt_later)):np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(y,y2);np.testing.assert_array_equal(ids,ids2)
    n=len(y)
    with np.load(BANK/'design.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        folds,reserved=z['folds'][0],z['reserved']
    with np.load(OLD/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[:n]);np.testing.assert_array_equal(z['evaluated'],known)
        one={name:z[name] for name in ('conditioned','original')}
    device='Original pilot MPS; CPU numerical check; remaining ordinary/cluster contexts each isolated, capped MPS if available or CPU.'
    ordinary=np.full(n,np.nan);conditional=ordinary.copy()
    result=dict(reference='59258194',alternate_reference='59257434',mode='default',members=4,device=device,limit=LIMIT,seed=SEED,
                formula='logit(top)+0.5*((logit(cluster4)-logit(ordinary4))-(logit(cluster1)-logit(ordinary1))); each p clipped to [1e-7,1-1e-7]',
                pilot='Expand if the paired replacement gains in total, and both pilots are nonnegative or both direct retrieval results improve with a nonnegative later replacement.',
                release='Freeze only if net replacement is positive overall, at least three folds improve and later net is nonnegative.',
                folds={},status='running')
    for k in (4,0,1,2,3):
        revised,entry=evaluate_fold(k,x,group,ids,y,current,known,later,folds,reserved,one,ordinary,conditional)
        alt_revised=replacement(combined[:n],conditional,ordinary,one['conditioned'],one['original'])
        entry['replacement_vs_59257434']=metrics(y,combined[:n],alt_revised,known&(folds[:n]==k))
        result['folds'][str(k)]=entry
        used=known&np.isfinite(conditional)
        result['evaluated']={tag:dict(replacement_vs_59258194=metrics(y,current[:n],revised,mask),four_cluster_vs_four_ordinary=metrics(y,ordinary,conditional,mask),replacement_vs_59257434=metrics(y,combined[:n],alt_revised,mask))
                             for tag,mask in [('all',used),('early',used&~later),('later',used&later)]}
        print(k,entry['replacement_vs_59258194'],entry['four_cluster_vs_four_ordinary'],flush=True)
        if k==0:
            pilot=list(result['folds'].values())
            qualifies=(sum(v['replacement_vs_59258194']['net'] for v in pilot)>0 and pilot[0]['replacement_vs_59258194']['net']>=0 and
                       (all(v['replacement_vs_59258194']['net']>=0 for v in pilot) or all(v['four_cluster_vs_four_ordinary']['net']>0 for v in pilot)))
            if not qualifies:
                result['status']='pilot_did_not_support_replacement'
        REPORT.write_text(json.dumps(result,indent=2)+'\n')
        if result['status']!='running':
            break
    else:
        assert np.array_equal(used,known)
        result['status']='complete'
        REPORT.write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(OUT/'aligned.npz',ids=ids[:n],y=y,known=known,later=later,observed=used,
                        ordinary4=ordinary,cluster4=conditional,top=current[:n],updated=revised,combined59257434=combined[:n],combined_replacement=alt_revised)
    if result['status']=='complete' and result['evaluated']['all']['replacement_vs_59258194']['net']>0 and result['folds']['4']['replacement_vs_59258194']['net']>=0 and sum(v['replacement_vs_59258194']['net']>0 for v in result['folds'].values())>=3:
        freeze(x,group,ids,y,current,result)

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):run()
