"""Independently replay the files and count native disagreement with historical unanimous votes."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.gradient_context_d06.coverage import remaining_cohort
from experiments.frozen_export_inventory_d06.audit import decisions
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256
OUT=ROOT/"artifacts/retro_d06"
REPORT=ROOT/"reports/retro_d06"


def main():
    ids,y,m,known,late=load_members()
    report=json.loads((REPORT/"results.json").read_text())
    archive=json.loads((REPORT/"full.json").read_text())
    old=np.flatnonzero(known)
    pred=np.full((4,2,len(y)),np.nan)
    errors=[];memory=[];stats={}
    for tag in ("full", *(f"fold{i}" for i in range(5))):
        t,q=get_rows(tag)
        vals=[];train=[]
        proof=archive["banks"] if tag=="full" else report["sources"][tag]
        for j,info in enumerate(proof):
            file=OUT/f"{tag}_{j}.npz"
            assert sha256(file)==info["sha256"]
            with np.load(file) as z:
                np.testing.assert_array_equal(z["ids"],ids[q]);np.testing.assert_array_equal(z["t"],t)
                np.testing.assert_array_equal(z["labels"],y[z["s"]]);train.extend(z["s"].tolist());vals.append(z["p"])
            errors.append(max(info["decoded_public_error"],info["uniform_public_replay_error"],info["reverse_public_error"]))
            memory.append(info["peak_application_rss"])
        np.testing.assert_array_equal(np.sort(train),np.sort(t))
        assert not set(ids[train].astype("U4")) & set(ids[q].astype("U4"))
        votes=np.array(vals)
        if tag=="full":
            with np.load(OUT/"full_ensemble.npz") as z:
                result=np.mean(np.stack([*(m[i,q] for i in range(4)),votes[:,0].mean(0)]),axis=0)
                np.testing.assert_allclose(z["p"],result,atol=3e-16,rtol=0)
                np.testing.assert_array_equal(result>=.5,decisions(OUT/"full_replay.csv",ids[q]))
            stats["test_native_unanimous_vs_parent"]=int(np.all((votes[:,0]>=.5)!=(m[:,q].mean(0)>=.5)[None],axis=0).sum())
        else:
            pred[:,:,q]=votes
    yhat=pred[:,0,old].mean(0)>=.5
    measured=m[:,old].mean(0)>=.5
    individual=(m[:,old].sum(0)+pred[:,0,old].mean(0))>=2.5
    truth=y[old]
    for mask,section in ((np.ones(len(old),bool),"overall"),(late[old],"late")):
        ok0=measured[mask]==truth[mask];ok1=individual[mask]==truth[mask]
        expected=report[section]["blend"]
        assert (int((~ok0&ok1).sum()),int((ok0&~ok1).sum()))==(expected["repairs"],expected["harms"])
    summary,held,previous,eligible=remaining_cohort()
    np.testing.assert_array_equal(ids[old],held)
    assert summary == json.loads((ROOT/"reports/gradient_context_d06/coverage.json").read_text())
    dissent=previous!=truth;wrong=eligible&dissent;right=eligible&~dissent
    assert (wrong.sum(),right.sum())==(138,2681)
    def count(opposes):
        return {"correct_opposition_of_138":int((opposes&wrong).sum()),"incorrect_opposition_of_2681":int((opposes&right).sum())}
    all_scored=np.all((m[:,old]>=.5)==measured[None],axis=0)
    retro_dissent=np.all((pred[:,0,old]>=.5)!=measured[None],axis=0)
    def disagreement_scope(mask):
        corrected=(yhat==truth)&(measured!=truth)&mask
        harmed=(yhat!=truth)&(measured==truth)&mask
        real_c=(individual==truth)&(measured!=truth)&mask
        real_h=(individual!=truth)&(measured==truth)&mask
        return {"rows":int(mask.sum()),"native_repaired":int(corrected.sum()),"native_harmed":int(harmed.sum()),
                "primary_blend_repaired":int(real_c.sum()),"primary_blend_harmed":int(real_h.sum())}
    stats["raw_historical_disagreements"]={
        "all_four_scored_vs_all_four_retro":disagreement_scope(all_scored & retro_dissent),
        "scored_disputed_and_all_four_retro_against_mean":disagreement_scope(~all_scored & retro_dissent),
        "native_mean_vs_parent_mean":disagreement_scope(yhat!=measured),
    }
    stats.update(old_common=dict(native=count(yhat!=previous),
                                 all_four_contexts=count(np.all((pred[:,0,old]>=.5)!=previous[None],axis=0)),
                                 fixed_blend=count(individual!=previous)),
                 max_native_or_uniform_public_probability_error=max(errors),peak_single_bank_application_rss=max(memory),
                 learned_minus_uniform_absolute_probability_change_percentiles=np.percentile(
                     np.abs(pred[:,0,old].mean(0)-pred[:,1,old].mean(0)),[50,90,99,100]).tolist())
    (REPORT/"review.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)


if __name__=="__main__":
    main()
