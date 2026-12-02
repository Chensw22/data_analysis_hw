"""Predict using both closest specialist contexts; temperature uses only training distances."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiments/lightpfn_d02"))
from run import DESIGN, load_manifest
from experiments.causilo_cluster_context_d02.cluster_separation import distance_matrices
from experiments.causilo_cluster_context_d02.run import RELEASE, CausiloClassifier, SEED, LIMIT, K
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load_cluster

ART=ROOT/"artifacts"
SCORED=ART/"proposal_rank_first_cluster_context"
CACHE=ART/"causilo_soft_clusters_d02"
REPORT=ROOT/"reports/causilo_soft_clusters_d02"
VERSION="rank_first_soft_cluster_assignment"


def ordering(d):
    labels=np.argsort(d,axis=1,kind="stable")[:,:2]
    squared=np.take_along_axis(d,labels,axis=1)**2
    return labels,squared[:,1]-squared[:,0]


def odds(p):
    return logit(np.asarray(p,dtype=np.float64).clip(1e-7,1-1e-7))


def replay(champion,closest,runner_up,weight):
    # soft = (1-w)*logit(closest) + w*logit(runner_up); replace half of the difference.
    return expit(odds(champion)+.5*weight*(odds(runner_up)-odds(closest)))


def compare(y,a,b):
    before=(a>=.5)==y
    after=(b>=.5)==y
    return dict(rows=len(y),correct=int(after.sum()),previous_correct=int(before.sum()),
                fixed=int((~before & after).sum()),harmed=int((before & ~after).sum()),net=int(after.sum()-before.sum()),
                log_loss=float(-np.log(np.where(y,b,1-b).clip(1e-8)).mean()))


def score_fold(model,x,y,g,ids,k,t,q,closest,full_packet):
    CACHE.mkdir(exist_ok=True)
    path=CACHE/f"fold{k}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"],ids[q])
            np.testing.assert_array_equal(z["train"],ids[t])
            np.testing.assert_array_equal(z["closest"],closest)
            return z["runner_up"],z["weight"],float(z["temperature"])
    assert not np.isin(g[t],g[q]).any()
    td,qd=distance_matrices(x,t,q)
    _,tg=ordering(td)
    labels,qg=ordering(qd)
    median=float(np.median(tg))
    temperature=median/np.log(4)
    assert temperature>0 and np.isclose(expit(-median/temperature),.2)
    section=expit(-qg/temperature)
    assert ((section>=0)&(section<=.5)).all()
    second=np.full(len(q),np.nan)
    for c in range(K):
        bank=np.sort(t[np.argsort(td[:,c],kind="stable")[:LIMIT]])
        original=np.flatnonzero(labels[:,0]==c)
        if k=="full":
            np.testing.assert_array_equal(bank,full_packet["context_train_indices"][c])
            np.testing.assert_array_equal(labels[:,0],full_packet["query_cluster"])
        else:
            with np.load(ART/"causilo_cluster_context_d02"/f"fold{k}_cluster{c}.npz") as z:
                np.testing.assert_array_equal(bank,z["selected"])
                np.testing.assert_array_equal(q[original],z["ask"])
        positions=np.flatnonzero(labels[:,1]==c)
        if not len(positions):
            continue
        model.fit(x.iloc[bank],y[bank].astype(int))
        # Reproduce a few routed closest results with this exact fitted estimator.
        if len(original):
            sample=original[np.linspace(0,len(original)-1,min(3,len(original)),dtype=int)]
            repeated=model.predict_proba(x.iloc[q[sample]])[:,1]
            np.testing.assert_allclose(repeated,closest[sample],atol=2e-5,rtol=0)
        for part in np.array_split(positions,(len(positions)+95)//96):
            second[part]=model.predict_proba(x.iloc[q[part]])[:,1]
    assert np.isfinite(second).all()
    np.savez_compressed(path,ids=ids[q],train=ids[t],nearest_id=labels[:,0],second_id=labels[:,1],
                        closest=closest,runner_up=second,weight=section,temperature=temperature)
    return second,section,temperature


def freeze(ids,champion,closest,second,weight,stats):
    name=f"proposal_{VERSION}"
    target,report=ART/name,ROOT/"reports"/name
    target.mkdir(exist_ok=True)
    packet=target/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,champion=champion,closest=closest,runner_up=second,weight=weight)
    with np.load(packet) as z:
        for key,value in [("ids",ids),("champion",champion),("closest",closest),("runner_up",second),("weight",weight)]:
            np.testing.assert_array_equal(z[key],value)
        loaded=replay(z["champion"],z["closest"],z["runner_up"],z["weight"])
    p=replay(champion,closest,second,weight)
    np.testing.assert_array_equal(p,loaded)
    assert np.any((p>=.5)!=(champion>=.5))
    file=target/"submission.csv"
    pd.DataFrame({"PassengerId":ids,"Transported":p>=.5}).to_csv(file,index=False)
    valid=validate_submission(file,ROOT/"data/official/test.csv")
    if any(json.loads(a.read_text()).get("file_sha256")==valid["sha256"] for a in (ROOT/"reports").glob("*/online_attempts/*.json")):
        raise ValueError("This test decision vector already has an official score.")
    pd.DataFrame(dict(PassengerId=ids,probability=p,reload_probability=loaded)).to_csv(target/"test_probabilities.csv",index=False)
    manifest=dict(**valid,version=VERSION,training_rows=8693,model_sha256=sha256(packet),reload_difference=0,
                  changed=int(np.sum((p>=.5)!=(champion>=.5))))
    selection=dict(version=VERSION,reference=59258194,results=stats,method="Actual second-nearest 2048-member support specialist. "
        "Second expert weight is sigmoid(-squared distance gap / temperature), with the median training gap at weight .2. "
        "Transfer half the logit difference between the soft and original closest experts.")
    report.mkdir(exist_ok=True)
    for folder in (target,report):
        for key,data in (("manifest",manifest),("selection",selection)):
            (folder/f"{key}.json").write_text(json.dumps(data,indent=2)+"\n")


def run():
    torch.set_num_threads(2)
    x,y,g,ids=load_manifest()
    n=len(y)
    ids0,y0,champ,known,late=load_cluster()
    np.testing.assert_array_equal(ids,ids0)
    np.testing.assert_array_equal(y,y0)
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    with np.load(ART/"causilo_cluster_context_d02/aligned.npz") as z:
        original=z["conditioned"]
        np.testing.assert_array_equal(ids[:n],z["ids"])
    model=CausiloClassifier(mode="light",device="mps",checkpoint_path=RELEASE/"model.safetensors",
                            random_state=SEED,max_context=LIMIT,use_kv_cache=True)
    predictions=np.full(n,np.nan)
    report={"reference":59258194, "folds":{}, "method":"Original six centers, 2,048 training passengers per expert. "
            "Second expert actually scores rows assigned to the second-nearest center. Temperature = median training "
            "squared-distance gap divided by log(4). No labels enter gate selection."}
    REPORT.mkdir(exist_ok=True)
    for k in (4,0,1,2,3):
        t=np.flatnonzero(~reserved & (fold!=k))
        q=np.flatnonzero(known & (fold==k))
        second,w,temp=score_fold(model,x,y,g,ids,k,t,q,original[q],None)
        result=replay(champ[q],original[q],second,w)
        soft=expit(odds(original[q])+w*(odds(second)-odds(original[q])))
        stats=dict(temperature=temp,second_weight_mean=float(w.mean()), expert=compare(y[q],original[q],soft),
                   transfer=compare(y[q],champ[q],result))
        predictions[q]=result
        report["folds"][str(k)]=stats
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,stats,flush=True)
    assert np.isfinite(predictions[known]).all()
    report["overall"]=compare(y[known],champ[:n][known],predictions[known])
    if report["overall"]["net"]>0:
        q=np.arange(n,len(ids))
        with np.load(SCORED/"prediction_packet.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids[q])
            closest=z["conditional"]
            second,w,temp=score_fold(model,x,y,g,ids,"full",np.arange(n),q,closest,z)
        p=replay(champ[q],closest,second,w)
        changes=int(((p>=.5)!=(champ[q]>=.5)).sum())
        report["actual_test"]={"rows":len(q),"changed":changes,"temperature":temp}
        if changes:
            freeze(ids[q],champ[q],closest,second,w,report)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["overall"],flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
