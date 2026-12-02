"""Run one bounded-context, four-member fit in a new process to release its workspace."""
import sys
import time
from pathlib import Path
import resource
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/lightpfn_d02'))
from run import load_manifest
RELEASE=ROOT/'artifacts/causilo_d02'
sys.path.insert(0,str(RELEASE/'packages'))
from causilo import CausiloClassifier


def run(plan, output, device):
    x,y,group,_=load_manifest()
    with np.load(plan) as z:
        train,query=z['train'],z['query']
    assert len(train)>=2048 and not np.isin(group[train],group[query]).any()
    # Four ordinary members have independent sampled contexts. CPU consumes less space and has
    # avoided GPU spill/retries for the larger query partitions on this machine.
    if Path(output).stem.endswith('_ordinary'):
        device='cpu'
    if device=='mps':
        torch.mps.set_per_process_memory_fraction(.60)
    model=CausiloClassifier(checkpoint_path=RELEASE/'model.safetensors',device=device,mode='default',
                            random_state=441,max_context=2048,use_kv_cache=True)
    start=time.monotonic()
    model.fit(x.iloc[train],y[train])
    p=np.concatenate([model.predict_proba(x.iloc[q])[:,1] for q in np.array_split(query,(len(query)+63)//64)])
    assert np.isfinite(p).all()
    np.savez_compressed(output,train=train,query=query,p=p,device=device,seconds=time.monotonic()-start,
                        final_mps_driver_mib=torch.mps.driver_allocated_memory()/(1024**2) if device=='mps' else 0,
                        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2))
    print(f'{Path(output).stem}: {len(query)} passengers in {time.monotonic()-start:.1f}s',flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):run(*sys.argv[1:])
