"""Replay the author's classifier and a matched intervention on its final depth mixer."""
from pathlib import Path
import gc
import json
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.retro_d06.probe import arrays, fields, model, OUT, REPORT
from experiments.retro_d06.fetch import sha, WEIGHT
import numpy as np
import torch
from scipy.special import expit

PROTO = REPORT/"protocol.json"


def banks(rows, groups):
    book, counts = np.unique(groups[rows], return_counts=True)
    rng = np.random.default_rng(82540)
    order = rng.permutation(len(book))
    mass = np.zeros(4,int)
    assignment = np.empty(len(book),int)
    for i in order:
        k = np.argmin(mass)
        assignment[i] = k
        mass[k] += counts[i]
    bank = assignment[np.searchsorted(book,groups[rows])]
    assert mass.max()-mass.min() <= counts.max()
    return [rows[bank==k] for k in range(4)]


def decode(chunks, cls, temperature):
    assert len(chunks)==len(cls)==4
    corrected = [v[0][:,s[:2]] for v,s in zip(chunks,cls,strict=True)]
    logits = np.mean(corrected,axis=0)
    return expit((logits[:,1]-logits[:,0])/temperature)


def forecasts(estimator, x, q):
    predictor = estimator.model_.icl_predictor
    mixer = predictor.tf_icl.output_attn_res
    assert len(predictor.tf_icl.blocks)==12 and mixer.use_softmax
    shuffle = [np.asarray(s) for v in estimator.ensemble_generator_.class_shuffles_.values() for s in v]
    assert len(shuffle)==4 and all(set(s[:2]) == {0,1} for s in shuffle)
    assert set(estimator.model_kv_cache_)=={f"{name}_plain" for name in ("none","power","quantile","asinh")}
    saved, neutral = [],[]
    widths = set()
    def hook(module, inputs, output):
        partial, blocks = inputs
        sources = torch.cat((blocks,partial.unsqueeze(-2)),dim=-2)
        widths.add(sources.shape[-2])
        average = sources.float().mean(-2)
        for dest, a in ((saved,output),(neutral,average)):
            logits = predictor.decoder(predictor.ln(a))[...,:2]
            dest.append(logits.detach().cpu().numpy().astype(float))
    scores = np.empty((2,len(q)))
    errors=[]
    with torch.inference_mode():
        for start in range(0,len(q),192):
            rows=q[start:start+192]
            saved.clear(); neutral.clear()
            reg = mixer.register_forward_hook(hook)
            try:
                baseline=estimator.predict_proba(x.iloc[rows])[:,1]
            finally:
                reg.remove()
            p=decode(saved,shuffle,estimator.softmax_temperature)
            n=decode(neutral,shuffle,estimator.softmax_temperature)
            error=float(np.max(abs(p-baseline))); errors.append(error)
            assert error < 2e-5,(error,len(saved))
            scores[:,start:start+len(rows)] = baseline,n
        # Independent author replay: zero only the final projection. Its softmax then weights every source equally.
        ix=np.linspace(0,len(q)-1,min(24,len(q))).astype(int)[::-1]
        orig=mixer.proj.weight.detach().clone()
        assert torch.linalg.vector_norm(orig)>0
        try:
            mixer.proj.weight.zero_()
            direct=estimator.predict_proba(x.iloc[q[ix]])[:,1]
        finally:
            mixer.proj.weight.copy_(orig)
        ordinary=estimator.predict_proba(x.iloc[q[ix]])[:,1]
    em=float(np.max(abs(scores[1,ix]-direct))); er=float(np.max(abs(scores[0,ix]-ordinary)))
    assert max(em,er)<8e-5,(em,er)
    assert len(widths)==1 and next(iter(widths))>1
    checks=dict(decoded_public_error=max(errors),uniform_public_replay_error=em,reverse_public_error=er,
                source_count=int(next(iter(widths))),num_classes=len(estimator.classes_),views=len(shuffle),
                norms=list(estimator.model_kv_cache_),class_shuffles=[v[:2].tolist() for v in shuffle],
                output_score_norm=float(torch.linalg.vector_norm(orig)),native_uniform_mean_abs=float(np.mean(abs(scores[0]-scores[1]))))
    return scores, checks


def single(tag,num):
    torch.set_num_threads(1)
    assert sha(OUT/"retro_cls.ckpt")==WEIGHT
    x,y,g,ids=fields(); t,q=arrays(tag)
    split=banks(t,g)
    s=split[num]
    assert not np.intersect1d(g[s],g[q]).size and not np.intersect1d(g[s],g[np.setdiff1d(t,s)]).size
    est=model("cpu",True,None,82541+num,4)
    start=time.perf_counter()
    est.fit(x.iloc[s],y[s])
    assert list(est.classes_)==[0,1]
    mid=time.perf_counter()
    p,check=forecasts(est,x,q)
    check.update(fit_seconds=mid-start,predict_seconds=time.perf_counter()-mid,
                 peak_application_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert np.isfinite(p).all() and (p>0).all() and (p<1).all()
    path=OUT/f"{tag}_{num}.npz";tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,s=s,t=t,q=q,ids=ids[q],support=ids[s],labels=y[s],p=p,
                        protocol=sha(PROTO),weight=WEIGHT,checks=json.dumps(check))
    tmp.replace(path)
    print(tag,num,len(s),len(q),round(check["fit_seconds"],1),round(check["predict_seconds"],1),
          round(check["peak_application_rss"]/2**30,2),flush=True)


def main(tags):
    for tag in tags:
        for num in range(4):
            p=OUT/f"{tag}_{num}.npz"
            if not p.exists():
                subprocess.run([sys.executable,"-Bu",__file__,tag,str(num)],check=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[2].isdigit():
        single(sys.argv[1],int(sys.argv[2]))
    else:
        main(sys.argv[1:])
