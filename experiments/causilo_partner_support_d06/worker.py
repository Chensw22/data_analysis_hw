"""One original four-member CPU Causilo fit on one precomputed 2048-row support."""
import json
from pathlib import Path
import resource
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.causilo_partner_support_d06.geometry import OUT,BASE,ARMS
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256

RELEASE=ROOT/'artifacts/causilo_d02'
WEIGHT='b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2'

def main(tag,c,arm):
    from threadpoolctl import threadpool_limits
    import torch
    sys.path.insert(0,str(RELEASE/'packages'))
    from causilo import CausiloClassifier
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,y,g,ids=load_manifest()
    plan=OUT/f'{tag}_plan.npz'
    with np.load(plan) as z:
        support=z['support'][c,ARMS.index(arm)]
        # Same query order and chunks as the earlier four-member worker for exact control compatibility.
        q=z['q'][z['routing']==c]
    assert len(support)==len(np.unique(support))==2048 and np.all(np.diff(support)>0) and not np.isin(g[support],g[q]).any()
    assert x.shape[1]==15 and sha256(RELEASE/'model.safetensors')==WEIGHT
    model=CausiloClassifier(checkpoint_path=RELEASE/'model.safetensors',device='cpu',mode='default',
                            random_state=441,max_context=2048,use_kv_cache=True)
    with threadpool_limits(1):
        model.fit(x.iloc[support],y[support])
        state=model._engine.state
        assert not hasattr(state,'members') and len(state.dataset.targets)==2048
        assert len(state.dataset.ensemble.feature_signs)==4 and state.dataset.frequencies is None
        np.testing.assert_array_equal(model.classes_,[0,1])
        p=np.concatenate([model.predict_proba(x.iloc[rows])[:,1] for rows in np.array_split(q,(len(q)+63)//64)])
    assert np.isfinite(p).all() and ((p>0)&(p<1)).all()
    dest=OUT/f'{tag}_{c}_{arm}.npz'
    tmp=dest.with_suffix('.tmp.npz')
    seconds=time.monotonic()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    np.savez_compressed(tmp,p=p,s=support,q=q,ids=ids[q],labels=y[support],plan=sha256(plan),device='cpu',
                        features=list(x.columns),members=4,cap=2048,seed=441,weight=WEIGHT,seconds=seconds,rss_mib=rss)
    tmp.replace(dest)
    print(tag,c,arm,len(q),round(seconds,2),round(rss),flush=True)

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
