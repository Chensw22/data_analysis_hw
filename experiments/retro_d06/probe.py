"""Measure author CPU/MPS paths and compare cached to uncached predictions before outcome scoring."""
from pathlib import Path
import gc, json, resource, sys, time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/retro_d06'; REPORT=ROOT/'reports/retro_d06'
sys.path[:0]=[str(OUT/'author/src'),str(ROOT)]
import numpy as np
import torch
from retro import RetroClassifier
from experiments.lightpfn_d02.run import load_manifest
from experiments.retro_d06.fetch import WEIGHT,sha

def fields():
    x,y,g,ids=load_manifest()
    for c in ('HomePlanet','CryoSleep','Destination','VIP','Deck','Side'):
        x[c]=x[c].fillna('?').astype(object)
    return x,y,g,ids

def model(device, cached, norm, seed, n=1):
    return RetroClassifier(model_path=str(OUT/'retro_cls.ckpt'), allow_auto_download=False, device=device,
                           n_estimators=n, norm_methods=norm, batch_size=1, kv_cache=cached, n_jobs=1,
                           use_amp=False, use_fa3=False, random_state=seed, offload_mode='auto')

def arrays(tag):
    z=np.load(ROOT/f'artifacts/tabicl_hierarchical_regions_d04/{tag}_geometry.npz')
    return z['train'],z['q']

def run(device):
    torch.set_num_threads(1)
    assert sha(OUT/'retro_cls.ckpt')==WEIGHT
    x,y,g,ids=fields();t,q=arrays('fold4')
    t=t[np.linspace(0,len(t)-1,384).astype(int)];q=q[np.linspace(0,len(q)-1,64).astype(int)]
    out={};pred=[]
    for cache in (False,True):
        start=time.perf_counter();m=model(device,cache,'none',82541)
        m.fit(x.iloc[t],y[t]);mid=time.perf_counter()
        with torch.inference_mode():
            p=m.predict_proba(x.iloc[q])[:,1].astype(float)
        out[str(cache)]={'fit_seconds':mid-start,'predict_seconds':time.perf_counter()-mid}
        pred.append(p)
        assert np.isfinite(p).all() and (np.std(p)>.01)
        del m;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    err=float(np.max(np.abs(pred[0]-pred[1])))
    out.update(cache_dense_error=err,peak_application_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez_compressed(OUT/f'probe_{device}.npz',ids=ids[q],support=ids[t],dense=pred[0],cached=pred[1])
    (REPORT/f'probe_{device}.json').write_text(json.dumps(out,indent=2)+'\n');print(device,out,flush=True)

if __name__=='__main__':run(sys.argv[1])
