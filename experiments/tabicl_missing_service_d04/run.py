"""Match each context to the four service amounts visible for a missing-bill query."""
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

NAME = "tabicl_missing_service_d04"
OUT = ART/NAME
REPORT = ROOT/"reports"/NAME
VERSION = "rank_first_tabicl_four_visible_services"
BILLS = ["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]


def fit(tag):
    import torch
    from experiments.tababax_probe_d03.run import read_rows
    from experiments.tabicl_row_representation_d03.run import estimator
    torch.set_num_threads(1)
    x,y,ids,s,q=read_rows("full" if tag=="full" else int(tag))
    missing=x.iloc[q][BILLS].isna().to_numpy()
    natural=missing.sum(axis=1)==1
    mask=np.full(len(q),-1)
    mask[natural]=missing[natural].argmax(axis=1)
    if tag!="full":
        complete=np.flatnonzero(~missing.any(axis=1))
        permuted=np.random.default_rng(441).permutation(complete)
        mask[permuted]=np.arange(len(permuted))%len(BILLS)
    selected=mask>=0
    # A single binary classifier receives realistic missing values and a missing total.
    query_frame=x.iloc[q].copy()
    for j,field in enumerate(BILLS):
        query_frame.loc[mask==j,[field,"TotalPaid"]]=np.nan
    original=estimator(4,False)
    original.fit(x.iloc[s],y[s])
    binary=np.full(len(q),np.nan)
    chosen=np.flatnonzero(selected)
    for chunk in np.array_split(chosen,(len(chosen)+191)//192):
        binary[chunk]=original.predict_proba(query_frame.iloc[chunk])[:,1]
    del original
    gc.collect()
    marginalized=np.full(len(q),np.nan)
    for j,field in enumerate(BILLS):
        take=np.flatnonzero(mask==j)
        if not len(take):
            continue
        visible=[c for c in BILLS if c!=field]
        reduced=x.drop(columns=[field]).copy()
        reduced["TotalPaid"]=x[visible].sum(axis=1,min_count=4)
        assert reduced.iloc[q[take]].TotalPaid.notna().all()
        model=estimator(4,False)
        model.fit(reduced.iloc[s],y[s])
        for chunk in np.array_split(take,(len(take)+191)//192):
            marginalized[chunk]=model.predict_proba(reduced.iloc[q[chunk]])[:,1]
        del model
        gc.collect()
    np.testing.assert_array_equal(np.isfinite(binary),selected)
    np.testing.assert_array_equal(np.isfinite(marginalized),selected)
    path=OUT/f"{tag}.npz"
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,q=q,ids=ids[q],support=ids[s],natural=natural,mask=mask,
                        native=binary,marginalized=marginalized)
    temp.replace(path)


def main():
    ids,y,base,known,late=load_crossed_region()
    n=len(y)
    oof,synthetic_before,synthetic_after=(np.full(n,np.nan) for _ in range(3))
    report=dict(reference=59326492, folds={}, method="When exactly one service amount is absent, train "
                "a four-member TabICL on the same 2048 people but omit that service from the whole context "
                "and recompute the total from the four visible services. Contrast against native TabICL "
                "on the identical masked queries. Separately hide one randomly assigned bill on complete "
                "held-out passengers; their true transport outcomes test the same intervention.")
    for k in (4,0,1,2,3,"full"):
        tag=str(k)
        path=OUT/f"{tag}.npz"
        if not path.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",__file__,tag],check=True)
        name=tag if k=="full" else f"fold{k}"
        with np.load(path) as z, np.load(ART/"tabicl_cluster_context_d02"/f"{name}_ordinary.npz") as signed:
            q,natural=z["q"],z["natural"]
            np.testing.assert_array_equal(ids[q],z["ids"])
            np.testing.assert_array_equal(q,signed["ask"])
            np.testing.assert_array_equal(z["support"],signed["support_ids"])
            native,changed=z["native"],z["marginalized"]
            artificial=(z["mask"]>=0)&~natural
        a=np.where(natural,native,.5)
        b=np.where(natural,changed,.5)
        pred=replay(base[q],a,b,.5,1e-7)
        np.testing.assert_array_equal(pred[~natural]>=.5,base[q][~natural]>=.5)
        if k=="full":
            np.testing.assert_array_equal(q,np.arange(n,len(ids)))
            report["test_natural"]=int(natural.sum())
            report["changed_vs_59326492"]=int(((base[q]>=.5)!=(pred>=.5)).sum())
            freeze(ids[q],base[q],a,b,pred,report,version=VERSION)
            break
        oof[q]=pred
        synthetic_before[q[artificial]],synthetic_after[q[artificial]]=native[artificial],changed[artificial]
        report["folds"][k]=dict(champion=comparison(y[q[natural]],base[q[natural]],pred[natural]),
                                natural=comparison(y[q[natural]],native[natural],changed[natural]),
                                artificial=comparison(y[q[artificial]],native[artificial],changed[artificial]))
        obs=np.isfinite(oof)
        synth=np.isfinite(synthetic_before)
        report["all"]=comparison(y[obs],base[:n][obs],oof[obs])
        report["later"]=comparison(y[late],base[:n][late],oof[late])
        report["artificial"]=comparison(y[synth],synthetic_before[synth],synthetic_after[synth])
        valid_mask_test=report["artificial"]["after_log_loss"]<report["artificial"]["before_log_loss"]
        stop=k==0 and report["all"]["net"]<=0 and not valid_mask_test
        if k==3:
            np.testing.assert_array_equal(obs,known)
            stop=report["all"]["net"]<=0 or not valid_mask_test
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["all"]["net"],report["artificial"]["net"],report["status"],flush=True)
        if stop:
            break


if __name__=="__main__":
    for d in (OUT,REPORT):
        d.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv)==2:
            fit(sys.argv[1])
        else:
            main()
