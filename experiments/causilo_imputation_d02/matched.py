"""Fit and query Causilo in the same completed manifest, paired by imputation draw."""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from evaluate import CausiloClassifier, OUT, RELEASE, REPORT, adjust, as_features, load, load_manifest, stats


def run():
    torch.set_num_threads(3)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    base,y,g,ids=load_manifest()
    roster,labels,leader,known,later=load()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,labels)
    n=len(y)
    leader=leader[:n]
    score=np.full((n,3),np.nan)
    gaps=np.zeros(n,bool)
    for k in (4,0):
        fit=OUT/f"fold{k}_train_design.pkl"
        held=OUT/f"fold{k}_design.pkl"
        key=hashlib.sha256(fit.read_bytes()+held.read_bytes()+Path(__file__).read_bytes()+device.encode()).hexdigest()
        with fit.open("rb") as file:
            rows,t,tids,raw_train,train_draws,_=pickle.load(file)
        with held.open("rb") as file:
            q,expected_t,qids,native,query_draws,_=pickle.load(file)
        np.testing.assert_array_equal(rows,t)
        np.testing.assert_array_equal(t,expected_t)
        np.testing.assert_array_equal(ids[t],tids)
        np.testing.assert_array_equal(ids[q],qids)
        assert not np.intersect1d(g[t],g[q]).size
        train_base=base.iloc[t].reset_index(drop=True)
        query_base=base.iloc[q].reset_index(drop=True)
        with np.load(OUT/f"fold{k}_scores.npz") as reference:
            np.testing.assert_array_equal(qids,reference["ids"])
            score[q,0]=reference["scores"][:,0]
        gaps[q]=native.isna().any(axis=1)
        values=np.empty((len(query_draws),len(q),2))
        for j,(train_pair,query_pair) in enumerate(zip(train_draws,query_draws,strict=True)):
            path=OUT/f"fold{k}_matched_draw{j}.npz"
            if path.exists():
                with np.load(path) as z:
                    assert z["key"].item()==key
                    np.testing.assert_array_equal(qids,z["ids"])
                    values[j]=z["p"]
                continue
            for arm,(training,testing) in enumerate(zip(train_pair,query_pair,strict=True)):
                x=as_features(training,train_base)
                xs=as_features(testing,query_base)
                assert not x.isna().any().any() and not xs.isna().any().any()
                model=CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",mode="light",max_context=2048,
                                        random_state=441,device=device,use_kv_cache=True)
                model.fit(x,y[t].astype(int))
                for b in np.array_split(np.arange(len(q)),(len(q)+95)//96):
                    values[j,b,arm]=model.predict_proba(xs.iloc[b])[:,1]
                del model
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,ids=qids,key=key,p=values[j])
            tmp.replace(path)
            print(f"fold {k} paired training/query draw {j+1}/{len(query_draws)}",flush=True)
        assert np.isfinite(values).all()
        score[q,1:]=values.mean(0)
    native,c,m=score.T
    selected=np.isfinite(native)
    c_native=adjust(leader,c,native)
    c_marginal=adjust(leader,c,m)
    arms={"conditional_vs_native":(native,c),"conditional_vs_marginal":(m,c),"marginal_vs_native":(native,m),
          "half_conditional_minus_native":(leader,c_native),"half_conditional_minus_marginal":(leader,c_marginal)}
    result={"reference":"59257434","device":device,"draws":5,"mode":"matched_train_and_query","results":{}}
    for key,mask in {"known":known,"early":known&~later,"later":later,"missing":gaps&known,
                     "complete":known&~gaps,"missing_later":later&gaps,"complete_later":later&~gaps}.items():
        result["results"][key]={a:stats(y,b,p,mask&selected) for a,(b,p) in arms.items()}
    np.savez_compressed(OUT/"screen_matched.npz",ids=ids[:n],known=known,evaluated=selected,gap=gaps,native=native,
                        conditional=c,marginal=m,half_conditional_minus_native=c_native,half_conditional_minus_marginal=c_marginal)
    (REPORT/"screen_matched.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["results"]["known"]),flush=True)


if __name__=="__main__":
    run()
