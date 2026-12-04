"""Replicate the local-versus-ordinary context contrast using TabICL's earlier classifier."""
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, representation_contexts

NAME = "tabicl_v11_context_d04"
OUT, REPORT = ART/NAME, ROOT/"reports"/NAME
FILE = "tabicl-classifier-v1.1-20250506.ckpt"
WEIGHT = OUT/FILE
REV = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
DIGEST = "bb42d1733b49fab3a7a9e42db648c8ff64d8d5705d93c039179add3bfb2db32b"
PREVIOUS = ART/"tabicl_row_representation_d03"
EPS = 1e-7


def fetch():
    url = f"https://huggingface.co/jingang/TabICL/resolve/{REV}/{FILE}"
    if not WEIGHT.exists():
        tmp = WEIGHT.with_suffix(".part")
        with urlopen(url, timeout=180) as src, tmp.open("wb") as dst:
            while block := src.read(1024*1024):
                dst.write(block)
        assert tmp.stat().st_size==108318621 and sha256(tmp)==DIGEST
        tmp.replace(WEIGHT)
    assert sha256(WEIGHT)==DIGEST
    info = dict(url=url, sha256=DIGEST, bytes=WEIGHT.stat().st_size, revision=REV, license="BSD-3-Clause",
                author_paper="https://arxiv.org/abs/2502.05564",
                metadata=f"https://huggingface.co/api/models/jingang/TabICL/revision/{REV}?blobs=true")
    (REPORT/"release.json").write_text(json.dumps(info,indent=2)+"\n")


def native(path, x, y, ids, s, q):
    if not path.exists():
        if not WEIGHT.exists():
            fetch()
        p = np.empty(len(q))
        if len(q):
            model = estimator(4,False).set_params(model_path=WEIGHT,checkpoint_version=FILE)
            model.fit(x.iloc[s],y[s])
            np.testing.assert_array_equal(model.classes_,[0,1])
            for start in range(0,len(q),256):
                rows = q[start:start+256]
                p[start:start+len(rows)] = model.predict_proba(x.iloc[rows])[:,1]
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[q], q=q, support=ids[s], labels=y[s], p=p, checkpoint=DIGEST)
        tmp.replace(path)
    with np.load(path) as saved:
        for key,expected in (("ids",ids[q]),("q",q),("support",ids[s]),("labels",y[s])):
            np.testing.assert_array_equal(saved[key],expected)
        assert saved["checkpoint"].item()==DIGEST
        p = saved["p"]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p


def matched_forecast(native_forecast, archive, tag, x, y, ids, s, q):
    ord1=native_forecast(archive/f"{tag}_ordinary.npz",x,y,ids,s,q)
    reg1=np.full(len(q),np.nan)
    with np.load(PREVIOUS/f"{tag}_geometry.npz") as geometry:
        supports,assignment,train=geometry["support"],geometry["assign"],geometry["train"]
        np.testing.assert_array_equal(s,geometry["anchor"])
        np.testing.assert_array_equal(q,geometry["query"])
    group=np.array([v[:4] for v in ids])
    assert not np.isin(group[q],group[train]).any()
    for c,support in enumerate(supports):
        selected=assignment==c
        assert len(np.unique(support))==2048 and np.isin(support,train).all()
        reg1[selected]=native_forecast(archive/f"{tag}_region{c}.npz",x,y,ids,support,q[selected])
    assert np.isfinite(reg1).all()
    return ord1,reg1,assignment


def evaluate(native_forecast, archive, report_dir, method, version, comparator):
    import torch
    torch.set_num_threads(1)
    ids,y,champ,known,late = load_crossed_region()
    n = len(y)
    other,_,eight,_,_ = load_eight_region()
    np.testing.assert_array_equal(other, ids)
    contexts = list(representation_contexts(ids,n,known))
    result=np.full((n,3),np.nan)
    report=dict(reference=59326492,method=method,gate=f"Stop if first two folds give neither higher native accuracy with retrieval in {comparator} nor a transferred accuracy gain. Require both gains in five folds before export.",folds={})
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        x,truth,roster,s,q = read_rows(k)
        np.testing.assert_array_equal(truth,y)
        np.testing.assert_array_equal(ids,roster)
        qq,ord2,reg2=contexts[-1 if k=="full" else k]
        np.testing.assert_array_equal(q,qq)
        np.testing.assert_array_equal(champ[q],replay(eight[q],ord2,reg2,.5,EPS))
        ord1,reg1,_=matched_forecast(native_forecast, archive, tag, x,y,ids,s,q)
        a,b,c,d=(logit(np.clip(v,EPS,1-EPS)) for v in (ord1,reg1,ord2,reg2))
        delta=(b-a)-(d-c)
        before=np.full(len(q),.5)
        # Encode a signed odds difference in two arrays for the standard export format.
        after=expit(delta/2)
        p=replay(champ[q],before,after,.5,EPS)
        np.testing.assert_allclose(p,expit(logit(champ[q])+.25*delta),rtol=1e-9,atol=1e-12)
        if k=="full":
            report["changed_vs_59326492"]=int(((p>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,p,report,version=version)
            return
        result[q]=np.column_stack([ord1,reg1,p])
        obs=np.isfinite(result[:,2])
        report["folds"][k]=dict(native=comparison(y[q],ord1,reg1),delta=comparison(y[q],champ[q],p))
        report["native"]=comparison(y[obs],result[obs,0],result[obs,1])
        report["all"]=comparison(y[obs],champ[:n][obs],result[obs,2])
        report["later"]=comparison(y[late],champ[:n][late],result[late,2])
        gains=[report[name]["net"] for name in ("native","all")]
        stop=(k==0 and max(gains)<=0) or (k==3 and min(gains)<=0)
        if k==3:
            np.testing.assert_array_equal(obs,known)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (report_dir/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (REPORT,OUT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        evaluate(native, OUT, REPORT,
                 "Hold the six regions, ordinary context, per-region 2048 supports and four preprocessing members fixed. Calculate the regional-versus-ordinary log-odds increment within each TabICL release, then average the two increments with equal weights. Use the original half coefficient from 59326492.",
                 "rank_first_tabicl_paired_retrieval_contrasts", "v1.1")
