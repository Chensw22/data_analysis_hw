"""Use native TabICLv2 regression on Bernoulli labels, matched to the scored classifier's support."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time
from urllib.request import urlopen

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
import torch
from tabicl import TabICLRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tababax_probe_d03.run import read_rows, paired
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region

OUT=ART/"tabicl_binary_reg_d04"
REPORT=ROOT/"reports"/OUT.name
NAME="tabicl-regressor-v2-20260212.ckpt"
REV="4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
DIGEST="0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
WEIGHT=OUT/NAME


def fetch():
    meta_url=f"https://huggingface.co/api/models/jingang/TabICL/revision/{REV}?blobs=true"
    with urlopen(meta_url,timeout=60) as f: meta=json.load(f)
    assert meta["sha"]==REV and meta["cardData"]["license"]=="bsd-3-clause"
    item,=[x for x in meta["siblings"] if x["rfilename"]==NAME]
    assert item["lfs"]["sha256"]==DIGEST and item["size"]==114324594
    url=f"https://huggingface.co/jingang/TabICL/resolve/{REV}/{NAME}"
    if not WEIGHT.is_file():
        temp=WEIGHT.with_suffix(".ckpt.part")
        if not temp.exists() or sha256(temp)!=DIGEST:
            with urlopen(url,timeout=180) as inp,temp.open("wb") as out:
                while block:=inp.read(1024*1024): out.write(block)
        assert sha256(temp)==DIGEST and temp.stat().st_size==item["size"]
        temp.replace(WEIGHT)
    assert sha256(WEIGHT)==DIGEST and WEIGHT.stat().st_size==item["size"]
    info=dict(model=NAME,license=meta["cardData"]["license"],authors="TabICL authors, Soda-Inria",
              hf_revision=REV,weights_url=url,weights_sha256=DIGEST,bytes=item["size"],
              tabicl_version=version("tabicl"),paper="https://arxiv.org/abs/2602.11139",
              code="https://github.com/soda-inria/tabicl",metadata=meta_url)
    (REPORT/"release.json").write_text(json.dumps(info,indent=2)+"\n")


def fit(tag,smoke=False):
    k="full" if tag=="full" else int(tag[-1])
    x,y,ids,support,query=read_rows(k)
    if smoke:
        support=support[np.linspace(0,len(support)-1,64,dtype=int)]
        query=query[np.linspace(0,len(query)-1,24,dtype=int)]
    path=OUT/("smoke.npz" if smoke else f"{tag}.npz")
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["query"],query)
            np.testing.assert_array_equal(z["support"],support)
            assert z["checkpoint_sha256"].item()==DIGEST
        return
    assert sha256(WEIGHT)==DIGEST
    start=time.monotonic()
    model=TabICLRegressor(n_estimators=4,model_path=WEIGHT,checkpoint_version=NAME,
                          allow_auto_download=False,device="cpu",n_jobs=1,random_state=441,batch_size=1,
                          kv_cache=False,use_amp=False,use_fa3=False)
    model.fit(x.iloc[support],y[support].astype(float))
    threshold=float(model.y_scaler_.transform([[.5]])[0,0])

    def forecast(q):
        upper, scaled_means=[],[]
        def get_distribution(module,args,distribution):
            quantiles=distribution.quantiles
            assert quantiles.ndim==3 and quantiles.shape[-1]==999
            z=torch.full_like(quantiles[...,0],threshold)
            mass=1-distribution.cdf(z)
            upper.append(mass.detach().cpu().numpy())
            scaled_means.append(quantiles.mean(-1).detach().cpu().numpy())
        handle=model.model_.quantile_dist.register_forward_hook(get_distribution)
        try:
            native=model.predict(x.iloc[q],output_type="mean").astype(float)
        finally:
            handle.remove()
        mass=np.concatenate(upper,axis=0)
        assert mass.shape==(4,len(q))
        mean4=np.concatenate(scaled_means,axis=0)
        means=model.y_scaler_.inverse_transform(mean4.reshape(-1,1)).reshape(mean4.shape)
        np.testing.assert_allclose(means.mean(0),native,rtol=0,atol=1e-6)
        return native,mass.mean(0).astype(float)

    rows=[forecast(query[i:i+384]) for i in range(0,len(query),384)]
    raw,tail=(np.concatenate(v) for v in zip(*rows))
    assert np.isfinite(raw).all() and np.isfinite(tail).all() and np.all((tail>=0)&(tail<=1))
    if smoke:
        alternate=forecast(query[::-1])
        for a,b in zip((raw,tail),alternate):
            np.testing.assert_allclose(a,b[::-1],rtol=0,atol=3e-5)
    seconds=time.monotonic()-start
    np.savez_compressed(path,raw_mean=raw,upper_mass=tail,query=query,support=support,query_ids=ids[query],
                        support_ids=ids[support],support_labels=y[support],checkpoint_sha256=DIGEST,
                        scaled_threshold=threshold,seconds=seconds,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(path.name,len(query),round(seconds,1),flush=True)


def scores(row):
    return {name:paired(row[:,0],row[:,a],row[:,b]) for name,a,b in (
        ("native_mean",1,2),("native_cdf",1,3),("transferred_mean",4,5),("transferred_cdf",4,6))}


def assess(tags):
    ids,y,p,known,late=load_crossed_region()
    evidence=dict(reference=59326492,method="Four regression members on float 0/1 targets. Native predictor mean is clipped to [.001,.999]; the diagnostic averages each member's native 1-CDF at the support-scaled threshold corresponding to .5. Each contrast subtracts the logits of matched ordinary four-view classification and adds half the difference to 59326492. Clip both experimental probabilities symmetrically to [.001,.999]; preserve the scored parent's original 1e-7 logit clip.",
                  gate="Expand when primary native mean and primary transferred mean each have positive pooled net correct across folds 4 and 0. CDF is diagnostic only.",folds={})
    panels=[]
    for t in tags:
        with np.load(OUT/f"{t}.npz") as z,np.load(ART/f"tabicl_four_view_d03/{t}_ordinary.npz") as c:
            q=z["query"]
            ctx=ART/f"tabicl_cluster_context_d02/{t}_ordinary.npz"
            assert c["source_hash"].item()==sha256(ctx) and str(c["device"])=="cpu"
            np.testing.assert_array_equal(q,c["query"])
            with np.load(ctx) as src:
                np.testing.assert_array_equal(z["support"],src["support"])
                np.testing.assert_array_equal(z["support_ids"],src["support_ids"])
                np.testing.assert_array_equal(z["query_ids"],ids[q])
                np.testing.assert_array_equal(z["support_labels"],y[src["support"]])
            mean,tail=(np.clip(z[key],.001,.999) for key in ("raw_mean","upper_mass"))
            base=c["p"]
            adjusted=[replay(p[q],np.clip(base,.001,.999),s,.5,1e-7) for s in (mean,tail)]
            row=np.column_stack((y[q],base,mean,tail,p[q],*adjusted))
            panels.append(row)
            evidence["folds"][t]=dict(scores=scores(row),seconds=float(z["seconds"]),peak_mib=float(z["peak_mib"]),
                                      unbounded_means=int(np.sum((z["raw_mean"]<0)|(z["raw_mean"]>1))))
    evidence["pooled"]=scores(np.concatenate(panels))
    evidence["eligible"]=all(evidence["pooled"][key]["net"]>0 for key in ("native_mean","transferred_mean"))
    if len(tags)==5:
        # The original pilot failed the native-accuracy rule. Its positive
        # transferred results motivated an independent check on the other folds.
        replication=np.concatenate([p for tag,p in zip(tags,panels) if tag in ("fold1","fold2","fold3")])
        evidence["replication"]=scores(replication)
        evidence["replication_design"]=(
            "After folds 4 and 0: keep the failed pilot gate. Test the unchanged mean-odds "
            "addition on folds 1,2,3, whose regression probabilities had not yet been calculated. "
            "The CDF remains diagnostic. No coefficient, threshold or member choice was tuned.")
    (REPORT/("pilot.json" if len(tags)==2 else "five.json")).write_text(json.dumps(evidence,indent=2)+"\n")
    print(evidence["eligible"],{k:v["net"] for k,v in evidence["pooled"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["fetch","fit","smoke","pilot","five"])
    parser.add_argument("tag",nargs="?",default="fold4")
    arg=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if arg.action=="fetch": fetch()
        elif arg.action in ("fit","smoke"): fit(arg.tag,arg.action=="smoke")
        else: assess(["fold4","fold0"] if arg.action=="pilot" else [f"fold{k}" for k in range(5)])
