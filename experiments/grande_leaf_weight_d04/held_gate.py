"""Estimate a GRANDE tree's leaf-specific reliability on bookings excluded from tree fitting."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.grande_leaf_weight_d04.run import REPORT,REV,source,train_model
from experiments.lightpfn_d02.run import load_manifest
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.xrfm_d02.evaluate import encode
from scored_context_incumbent import ART,load_label_sensitive

OUT=ART/"grande_held_booking_gate_d04"


def routing(model,data,rows):
    all_leaves,all_votes=[],[]
    with torch.no_grad():
        for chunk in np.array_split(rows,int(np.ceil(len(rows)/256))):
            x=torch.from_numpy(data[chunk])
            paths,weights=model.routing(x)
            assert torch.all((paths==0)|(paths==1)) and torch.all(paths.sum(dim=2)==1)
            leaves=paths.argmax(dim=2)
            votes=2.*(paths*model.leaf_classes_array.unsqueeze(0)).sum(dim=2)
            torch.testing.assert_close((weights*votes).sum(dim=1),2*model(x)[:,1],rtol=2e-5,atol=3e-6)
            all_leaves.append(leaves)
            all_votes.append(votes)
    return torch.cat(all_leaves),torch.cat(all_votes)


def fit_weights(leaves,votes,bias,y,n_fit,local):
    n_trees=votes.shape[1]
    global_change=torch.zeros(n_trees,requires_grad=True,dtype=torch.float64)
    leaf_change=torch.zeros_like(bias,dtype=torch.float64,requires_grad=local)
    params=[global_change,leaf_change] if local else [global_change]
    initial=bias[:,0].double()
    v=votes.double()
    target=torch.as_tensor(y,dtype=torch.float64)
    indices=torch.arange(n_trees)
    optimizer=torch.optim.LBFGS(params,max_iter=80,history_size=15,line_search_fn="strong_wolfe",
                                tolerance_grad=1e-7,tolerance_change=1e-10)
    def logits(block):
        weights=initial+global_change+leaf_change[indices,leaves[block]]
        return (weights.softmax(dim=1)*v[block]).sum(dim=1)
    def objective():
        optimizer.zero_grad()
        eta=logits(slice(0,n_fit))
        # Global and leaf deviations have independent fixed N(0, 2^2) priors.
        penalty=(global_change.square().sum()+leaf_change.square().sum())/8.
        loss=torch.nn.functional.binary_cross_entropy_with_logits(eta,target,reduction="sum")+penalty
        loss.backward()
        return loss
    optimizer.step(objective)
    with torch.no_grad():
        return logits(slice(n_fit,None)).sigmoid().numpy()


def forecast(tag,frame,y,groups,ids,model_type):
    geo=ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz"
    with np.load(geo) as z:
        train,q=z["train"],z["query"]
    assert not np.intersect1d(groups[train],groups[q]).size
    order=np.random.default_rng(2729).permutation(np.unique(groups[train]))
    mask=np.isin(groups[train],order[:len(order)//2])
    halves=(train[mask],train[~mask])
    assert not np.intersect1d(groups[halves[0]],groups[halves[1]]).size
    predictions=[]
    for i in (0,1):
        grow,cal=halves[i],halves[1-i]
        path=OUT/f"{tag}_{i}.npz"
        if not path.exists():
            table,_=encode(frame,grow)
            tree,_,_=train_model(model_type,table,y,grow,False)
            leaves,votes=routing(tree,table,np.r_[cal,q])
            scores=np.stack([fit_weights(leaves,votes,tree.estimator_weights.detach(),y[cal],len(cal),local)
                             for local in (False,True)])
            assert np.isfinite(scores).all()
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,ids=ids[q],q=q,grow=ids[grow],cal=ids[cal],grow_y=y[grow],
                                cal_y=y[cal],p=scores,source=REV)
            tmp.replace(path)
        with np.load(path) as z:
            for k,expected in (("ids",ids[q]),("q",q),("grow",ids[grow]),("cal",ids[cal]),
                               ("grow_y",y[grow]),("cal_y",y[cal]),("source",REV)):
                np.testing.assert_array_equal(z[k],expected)
            predictions.append(z["p"])
    combined=expit(logit(np.clip(predictions,1e-7,1-1e-7)).mean(0))
    return q,combined,[len(s) for s in halves]


def main():
    torch.set_num_threads(1)
    model_type=source()
    ids,y,best,known,later=load_label_sensitive()
    frame,truth,groups,roster=load_manifest()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,truth)
    n=len(y)
    oof=np.full((3,n),np.nan)
    report=dict(reference=59334900,folds={},
                method="Split the outer training pool in two by booking. Grow an upstream GRANDE ensemble with tree-wide weights on one half, freezing the resulting hard splits and leaf votes. Fit new mixing weights only on the other bookings. Allow leaf-specific weights in the treatment and tree-wide weights in the matched control with the same Gaussian shrinkage. Swap both halves, average their log odds, and transfer a quarter of the contrast. No held query books occur in either half.",
                gate="Stop after two folds if neither native nor transferred accuracy improves. Require both five-fold gains plus a nonnegative late fold or three positive folds before freezing.")
    for k in (4,0,1,2,3,"full"):
        q,p,sizes=forecast("full" if k=="full" else f"fold{k}",frame,y,groups,ids,model_type)
        score=replay(best[q],p[0],p[1],.25,1e-7)
        if k=="full":
            report["changed_vs_59334900"]=int(((score>=.5)!=(best[q]>=.5)).sum())
            freeze(ids[q],best[q],p[0],p[1],score,report,version="rank_first_grande_held_booking_gate",weight=.25)
            return
        oof[:,q]=[p[0],p[1],score]
        obs=np.isfinite(oof[2])
        report["folds"][k]=dict(delta=comparison(y[q],best[q],score),training_half_sizes=sizes)
        report["native"]=comparison(y[obs],oof[0,obs],oof[1,obs])
        report["all"]=comparison(y[obs],best[:n][obs],oof[2,obs])
        report["later"]=comparison(y[later],best[:n][later],oof[2,later])
        gains=[report[key]["net"] for key in ("native","all")]
        stop=k==0 and max(gains)<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            positive=sum(v["delta"]["net"]>0 for v in report["folds"].values())
            stop=min(gains)<=0 or (report["later"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"held_gate.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
