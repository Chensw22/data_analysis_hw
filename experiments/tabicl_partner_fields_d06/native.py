"""Run three matched public TabICLv2 classifier arms with torch isolated from CatBoost."""
from pathlib import Path
import gc,hashlib,json,resource,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from tabicl import TabICLClassifier
from importlib.metadata import version
from experiments.lightpfn_d02.run import load_manifest

OUT=ROOT/'artifacts/tabicl_partner_fields_d06';REPORT=ROOT/'reports'/OUT.name;PROTO=REPORT/'protocol.json'
WEIGHT=ROOT/'artifacts/pretrained/tabicl-classifier-v2-20260212.ckpt'
DIGEST='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
ARMS=('raw','real','sham')
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()

def model(cache):
    return TabICLClassifier(n_estimators=1, model_path=WEIGHT, allow_auto_download=False,checkpoint_version=WEIGHT.name,
                            device='cpu',batch_size=1,random_state=441,n_jobs=1,kv_cache=cache,use_amp=False,use_fa3=False,
                            norm_methods='none',feat_shuffle_method='none',class_shuffle_method='none')

def run(tag,bank):
    torch.set_num_threads(1)
    assert version('tabicl')=='2.2.0' and sha(WEIGHT)==DIGEST
    x,y,g,ids=load_manifest()
    for c in x.select_dtypes(include=['string','object']):x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    meta=json.loads((REPORT/'inputs.json').read_text())
    rolefile=OUT/f'{tag}_roles.npz';features=OUT/'features.npz'
    assert sha(rolefile)==meta['roles'][tag]['sha256'] and sha(features)==meta['feature_packet_sha256']
    with np.load(rolefile) as z:
        t,q,s=z['t'],z['q'],z['s'][bank]
        np.testing.assert_array_equal(g[s].shape,(2048,));np.testing.assert_array_equal(ids[s],z['support'][bank])
        np.testing.assert_array_equal(z['labels'][bank],y[s]);np.testing.assert_array_equal(z['query'],ids[q])
        assert not np.intersect1d(g[t],g[q]).size and not np.intersect1d(g[z['s'][0]],g[z['s'][1]]).size
    with np.load(features) as f:
        np.testing.assert_array_equal(ids,f['ids'])
        frames=[x,*[pd.concat((x,pd.DataFrame(f[a],columns=f['names'].tolist())),axis=1) for a in ARMS[1:]]]
    audit=np.linspace(0,len(q)-1,min(64,len(q))).astype(int)
    results=[];info={};shared=None
    for arm,frame in zip(ARMS,frames,strict=True):
        tick=time.monotonic();est=model(True)
        est.fit(frame.iloc[s],y[s])
        np.testing.assert_array_equal(est.classes_,[0,1])
        gen=est.ensemble_generator_
        checked=gen.transform(est.X_encoder_.transform(frame.iloc[q[audit]]),mode='both')
        assert list(checked)==['none']
        tensor,encoded_labels=checked['none']
        np.testing.assert_array_equal(encoded_labels[0],y[s])
        np.testing.assert_array_equal(gen.feature_shuffles_['none'][0],np.arange(frame.shape[1]))
        np.testing.assert_array_equal(gen.class_shuffles_['none'][0],[0,1])
        assert tensor.shape==(1,len(s)+len(audit),frame.shape[1])
        current=np.ascontiguousarray(tensor[0,:,:15])
        if shared is None:shared=current.copy()
        common_error=float(np.max(np.abs(current-shared)))
        assert common_error<2e-6,common_error
        mid=time.monotonic()
        with torch.inference_mode():
            p=np.concatenate([est.predict_proba(frame.iloc[q[k:k+256]])[:,1] for k in range(0,len(q),256)]).astype(float)
            reverse=est.predict_proba(frame.iloc[q[audit[::-1]]])[:,1][::-1]
        order_error=float(np.max(abs(reverse-p[audit])))
        assert order_error<3e-5,(arm,order_error)
        details={'fit_sec':mid-tick,'query_sec':time.monotonic()-mid,'first_15_preprocessed_maxdiff':common_error,
                 'preprocessed_15_sha256':hashlib.sha256(current.tobytes()).hexdigest(),'preprocessed_shape':list(tensor.shape),
                 'query_order_error':order_error}
        del est;gc.collect()
        if tag=='full' and bank==0:
            dense=model(False)
            dense.fit(frame.iloc[s],y[s])
            with torch.inference_mode():other=dense.predict_proba(frame.iloc[q[audit[::4]]])[:,1]
            details['dense_vs_cached_max_error']=float(np.max(abs(other-p[audit[::4]])))
            assert details['dense_vs_cached_max_error']<4e-5,(arm,details)
            del dense;gc.collect()
        assert p.shape==(len(q),) and np.isfinite(p).all() and (p>0).all() and (p<1).all()
        results.append(p);info[arm]=details
    info['peak_process_rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dest=OUT/f'{tag}_bank{bank}.npz';tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids[q],support=ids[s],s=s,q=q,t=t,labels=y[s],p=results,weight=DIGEST,role_sha256=sha(rolefile),
                        features_sha256=sha(features),protocol=sha(PROTO),arms=ARMS,info=json.dumps(info))
    tmp.replace(dest)
    print(tag,bank,len(s),len(q),round(info['peak_process_rss']/2**30,2),
          [round(i['fit_sec']+i['query_sec'],1) for i in list(info.values())[:3]],flush=True)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[2].isdigit():run(sys.argv[1],int(sys.argv[2]))
    else:
        for tag in sys.argv[1:]:
            for bank in (0,1):
                if not (OUT/f'{tag}_bank{bank}.npz').exists():
                    subprocess.run([sys.executable,'-Bu',__file__,tag,str(bank)],check=True)
