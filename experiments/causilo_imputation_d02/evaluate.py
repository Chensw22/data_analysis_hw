"""Average frozen Causilo predictions over paired conditional and marginal completed queries."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit,logit
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/lightpfn_d02"))
from run import load_manifest
sys.path.insert(0,str(ROOT))
from scored_context_incumbent import load
RELEASE=ROOT/"artifacts/causilo_d02"
sys.path.insert(0,str(RELEASE/"packages"))
from causilo import CausiloClassifier

OUT=ROOT/"artifacts/causilo_imputation_d02"
REPORT=ROOT/"reports/causilo_imputation_d02"
FEES=["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
CATEGORIES=["HomePlanet","Destination","Deck","Side","CryoSleep","VIP"]


def as_features(table, original):
    x=table.drop(columns="Cabin").copy()
    x[["Deck","CabinNumber","Side"]]=table.Cabin.str.split("/",expand=True)
    x["CabinNumber"]=pd.to_numeric(x.CabinNumber)
    x["BookingSize"]=original.BookingSize.to_numpy()
    x["TotalPaid"]=table[FEES].sum(axis=1,min_count=len(FEES))
    for c in CATEGORIES:
        x[c]=x[c].astype("string")
    return x[original.columns].reset_index(drop=True)


def stats(y,baseline,after,mask):
    b=(baseline[mask]>=.5)==y[mask]
    a=(after[mask]>=.5)==y[mask]
    return {"rows":len(a),"repaired":int((a&~b).sum()),"damaged":int((b&~a).sum()),
            "correct_before":int(b.sum()),"correct_after":int(a.sum())}


def adjust(parent,conditional,reference):
    def odds(p):
        return logit(np.clip(p,1e-7,1-1e-7))
    return expit(odds(parent)+.5*(odds(conditional)-odds(reference)))


def evaluate(all_folds):
    torch.set_num_threads(3)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    base,y,g,ids=load_manifest()
    roster,labels,leader,known,later=load()
    np.testing.assert_array_equal(roster,ids)
    np.testing.assert_array_equal(labels,y)
    n=len(y)
    p=np.full((n,3),np.nan)
    gap=np.zeros(n,dtype=bool)
    diagnostics={}
    for k in ([4,0,1,2,3] if all_folds else [4,0]):
        design=OUT/f"fold{k}_design.pkl"
        with design.open("rb") as fp:
            q,t,qids,native,draws,checks=pickle.load(fp)
        np.testing.assert_array_equal(ids[q],qids)
        with np.load(RELEASE/f"fold{k}.npz") as old:
            np.testing.assert_array_equal(t,old["train"])
            old_probs=pd.Series(old["p"],index=old["ids"]).loc[qids].values
        assert not np.intersect1d(g[t],g[q]).size
        gap[q]=native.isna().any(axis=1)
        unc=np.flatnonzero(gap[q])
        sentinel=np.flatnonzero(~gap[q])[:16]
        chosen=np.r_[unc,sentinel]
        original=base.iloc[q].reset_index(drop=True)
        pd.testing.assert_frame_equal(as_features(native,original),original)
        fn=OUT/f"fold{k}_scores.npz"
        key=hashlib.sha256(design.read_bytes()+Path(__file__).read_bytes()+device.encode()).hexdigest()
        if fn.exists():
            with np.load(fn) as saved:
                assert saved["key"].item()==key
                np.testing.assert_array_equal(qids,saved["ids"])
                p[q]=saved["scores"]
                diagnoses=json.loads(saved["diagnoses"].item())
        else:
            model=CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",mode="light",max_context=2048,
                                    random_state=441,device=device,use_kv_cache=True)
            model.fit(base.iloc[t],y[t].astype(int))
            def infer(data):
                return np.concatenate([model.predict_proba(data.iloc[qblock])[:,1] for qblock in
                                       np.array_split(np.arange(len(data)),(len(data)+95)//96)])
            native_score=infer(original)
            draw_scores=np.empty((len(draws),2,len(unc)),dtype=np.float64)
            sentinel_diff=0.
            sentinel_change=0
            for j,both in enumerate(draws):
                for arm,completed in enumerate(both):
                    x=as_features(completed,original)
                    assert not x.isna().any().any()
                    pd.testing.assert_frame_equal(x.iloc[~gap[q]],original.iloc[~gap[q]],check_dtype=False)
                    values=infer(x.iloc[chosen])
                    draw_scores[j,arm]=values[:len(unc)]
                    rep=values[len(unc):]
                    sentinel_diff=max(sentinel_diff,float(np.max(abs(rep-native_score[sentinel]))))
                    sentinel_change+=int(np.sum((rep>=.5)!=(native_score[sentinel]>=.5)))
            p[q]=native_score[:,None]
            p[q[unc],1:]=draw_scores.mean(0).T
            assert np.isfinite(p[q]).all()
            assert np.array_equal(p[q[~gap[q]],0],p[q[~gap[q]],1]) and np.array_equal(p[q[~gap[q]],0],p[q[~gap[q]],2])
            diagnoses={**checks,"complete_effective_probability_difference":0.0,
                       "sentinel_comparisons":len(sentinel)*2*len(draws),
                       "sentinel_max_probability_difference":sentinel_diff,"sentinel_label_changes":sentinel_change,
                       "native_decision_changes_vs_archived_cpu":int(((native_score>=.5)!=(old_probs>=.5)).sum()),
                       "native_max_difference_vs_archived_cpu":float(abs(native_score-old_probs).max())}
            tmp=fn.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,ids=qids,scores=p[q],key=key,draw_scores=draw_scores,
                                incomplete_rows=q[unc],diagnoses=json.dumps(diagnoses))
            tmp.replace(fn)
        diagnostics[k]=diagnoses
        print("fold",k,"missing",diagnoses["missing"],flush=True)
    native,conditional,marginal=p.T
    leader=leader[:n]
    selected=np.isfinite(native)
    cond_native=adjust(leader,conditional,native)
    cond_placebo=adjust(leader,conditional,marginal)
    placebo_native=adjust(leader,marginal,native)
    arms={"direct_conditional_vs_missing":(native,conditional),"direct_marginal_vs_missing":(native,marginal),
          "direct_conditional_vs_marginal":(marginal,conditional),"half_conditional_minus_missing":(leader,cond_native),
          "half_marginal_minus_missing":(leader,placebo_native),"half_conditional_minus_marginal":(leader,cond_placebo)}
    stage="all_folds" if all_folds else "screen"
    result={"reference":"59257434","mode":"query_only","stage":stage,"device":device,"diagnostics":diagnostics,"results":{}}
    for cohort,m in {"evaluated":known,"early":known&~later,"later":later,"eligible":known&gap,"eligible_later":later&gap}.items():
        result["results"][cohort]={name:stats(y,b,a,selected&m) for name,(b,a) in arms.items()}
    REPORT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/f"{stage}_query.npz",ids=ids[:n],known=known,evaluated=selected,gap=gap,
                        native=native,conditional=conditional,marginal=marginal,leader=leader,cond_native=cond_native,
                        cond_placebo=cond_placebo,placebo_native=placebo_native)
    (REPORT/f"{stage}_query.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["results"]["evaluated"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--all-folds",action="store_true")
    evaluate(parser.parse_args().all_folds)
