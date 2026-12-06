"""Paired from-scratch Trompt training with passenger-adaptive versus reset prompts."""
from pathlib import Path
import json
import gc
import hashlib
import resource
import sys
import tempfile
import time
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.special import logit,expit
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import FEES,get_rows
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.author_ensemble_forecasts_d05.run import CATEGORIES,references
from experiments.replicated_exclusion_d05.run import states
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256

REPORT=ROOT/"reports/trompt_boundary_d06"
OUT=ROOT/"artifacts"/REPORT.name
PROTOCOL=REPORT/"protocol.json"
RELEASE=OUT/"pytorch_frame-0.3.0-py3-none-any.whl"
SEED=67104
NUMERIC_FLAGS=("Age",*FEES,"CabinNumber","TotalPaid")


def train_fold(tag,table,y,ids,types):
    import torch
    from torch.nn import functional as F
    from torch_frame.data import Dataset
    from torch_frame.nn import Trompt
    t,q=get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"),ids[q].astype("U4")).size
    dest=OUT/f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            for key,target in [("t",t),("q",q),("ids",ids[q]),("labels",y[t]),("protocol",sha256(PROTOCOL))]:
                np.testing.assert_array_equal(z[key],target)
            assert z["p"].shape==(2,len(q)) and np.isfinite(z["p"]).all()
            return q,z["p"],json.loads(z["summary"].item())
    ds=Dataset(table.iloc[t].reset_index(drop=True),types).materialize()
    train=ds.tensor_frame
    held=ds.convert_to_tensor_frame(table.iloc[q].reset_index(drop=True))
    y_train=torch.as_tensor(y[t],dtype=torch.long)
    probabilities=[];meta={"support":len(t),"query":len(q),"arms":{}}
    def explicit(model,tf,reset):
        initial=model.x_prompt.repeat(len(tf),1,1)
        prompts=initial
        output=[]
        for encoder,cell in zip(model.encoders,model.trompt_convs,strict=True):
            embedded,_=encoder(tf)
            prompts=cell(embedded,initial if reset else prompts)
            output.append(model.trompt_decoder(prompts))
        return torch.stack(output,dim=1)
    for mode in ("reset","native"):
        start=time.monotonic();torch.manual_seed(SEED)
        model=Trompt(channels=16,out_channels=2,num_prompts=8,num_layers=3,col_stats=ds.col_stats,col_names_dict=train.col_names_dict)
        state_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
        if mode=="reset":first_hash=state_hash
        assert state_hash==first_hash
        def forward(tf):
            return model(tf) if mode=="native" else explicit(model,tf,True)
        optimizer=torch.optim.Adam(model.parameters(),lr=.0015)
        schedule=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=.95)
        rng=np.random.default_rng(SEED)
        model.train()
        for epoch in range(14):
            rows=rng.permutation(len(train))
            for j in range(0,len(rows),128):
                ix=torch.as_tensor(rows[j:j+128])
                logits=forward(train[ix])
                loss=F.cross_entropy(logits.flatten(0,1),y_train[ix].repeat_interleave(3))
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            schedule.step()
        model.eval()
        with torch.inference_mode():
            view=held[:min(16,len(held))]
            np.testing.assert_array_equal(explicit(model,view,False).numpy(),model(view).numpy())
            got=torch.cat([forward(held[j:j+128]).mean(1).softmax(-1)[:,1] for j in range(0,len(held),128)]).numpy()
            err=float(np.max(abs(forward(view).mean(1).softmax(-1)[:,1].numpy()-got[:len(view)])))
            assert err<1e-5
        assert np.isfinite(got).all()
        probabilities.append(got.astype(float))
        meta["arms"][mode]={"elapsed":time.monotonic()-start,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                            "params":sum(p.numel() for p in model.parameters()),"initial_state_digest":state_hash,"batch_error":err}
        print(tag,mode,round(meta["arms"][mode]["elapsed"],1),flush=True)
        del model,optimizer,schedule;gc.collect()
    p=np.stack(probabilities)
    with dest.with_suffix('.tmp.npz').open('wb') as f:
        np.savez_compressed(f,t=t,q=q,ids=ids[q],labels=y[t],p=p,summary=json.dumps(meta),protocol=sha256(PROTOCOL))
    dest.with_suffix('.tmp.npz').replace(dest)
    return q,p,meta


def assess(q,p,base,state,k):
    reset,native=p
    odds=lambda pr:logit(np.clip(pr,1e-7,1-1e-7))
    d=odds(native)-odds(reset)
    decile=np.searchsorted(np.quantile(base,np.arange(1,10)/10),base)
    cells=pd.DataFrame({"score":decile,"physical":state[q]})
    order=np.arange(len(q))
    rng=np.random.default_rng(67104+k)
    for group in cells.groupby(["score","physical"],sort=True).indices.values():
        seq=rng.permutation(group)
        order[seq]=np.roll(seq,1)
    near=np.zeros(len(q),bool)
    near[np.argsort(np.abs(base-.5),kind="stable")[:int(np.ceil(.2*len(q)))]]=True
    return {"q":q,"near":near,"p":np.stack([reset,native,base,expit(odds(base)+.25*d),
        expit(odds(base)+.25*d[order]),.8*base+.2*native,.8*base+.2*reset])}


def scores(batches,y,mask):
    q=np.concatenate([b["q"] for b in batches]);assert len(np.unique(q))==len(q)
    select=mask[q]
    p=np.concatenate([b['p'] for b in batches],axis=1)[:,select]
    target=y[q[select]]
    out={}
    for name,ref,actual in [("native_vs_reset",0,1),("transfer",2,3),("sham",2,4),("direct",2,5),("direct_reset",2,6)]:
        out[name]=comparison(target,p[ref],p[actual])
        out[name]["auc_before"]=float(roc_auc_score(target,p[ref]))
        out[name]["auc_after"]=float(roc_auc_score(target,p[actual]))
    return out


def run_model():
    import torch
    from torch_frame import stype
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    x,y,g,ids=load_manifest()
    mids,labels,members,known,late=load_members()
    np.testing.assert_array_equal(ids,mids);np.testing.assert_array_equal(y,labels)
    state=states(ids)
    mean=members.mean(0)
    types={}
    for c in list(x):
        if c in CATEGORIES:
            x[c]=x[c].fillna("__MISSING__").astype(str)
            types[c]=stype.categorical
        else:
            types[c]=stype.numerical
    for c in NUMERIC_FLAGS:
        x[c+"_missing"]=x[c].isna().astype(float)
        types[c+"_missing"]=stype.numerical
    for c in [*FEES,"TotalPaid"]: x[c]=np.log1p(x[c])
    result={"parents":MEMBERS,"protocol":sha256(PROTOCOL),"folds":{},"assignments":{}}
    for prefix in ("fold","alt"):
        batches=[]
        for k in (4,0,1,2,3):
            tag=f"{prefix}{k}"
            q,p,details=train_fold(tag,x,y,ids,types)
            base=mean[q] if prefix=="fold" else references(tag,ids,y,mean)["four_model"]
            b=assess(q,p,base,state,k);batches.append(b)
            result["folds"][tag]={"training":details,"sha256":sha256(OUT/f"{tag}.npz"),"scores":scores([b],y,np.ones(len(ids),bool))}
        near=np.zeros(len(ids),bool)
        for b in batches: near[b["q"][b["near"]]]=True
        total=scores(batches,y,np.ones(len(ids),bool));last=scores(batches,y,late)
        section={"overall":total,"late":last,"boundary_quintile":scores(batches,y,near),"other_four_quintiles":scores(batches,y,~near)}
        native=total["native_vs_reset"]
        section["passes"]=bool(total["transfer"]["net"]>max(0,total["sham"]["net"]) and
                               last["transfer"]["net"]>=0 and (native["net"]>0 or native["after_log_loss"]<native["before_log_loss"]))
        result["assignments"][prefix]=section
        (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(prefix,section["passes"],total["transfer"],flush=True)
        if not section["passes"]: break


if __name__=="__main__":
    assert sha256(RELEASE)==json.loads(PROTOCOL.read_text())["sha256"]
    with tempfile.TemporaryDirectory() as code:
        with zipfile.ZipFile(RELEASE) as wheel: wheel.extractall(code)
        sys.path.insert(0,code)
        # Use the existing matching Python 3.12 pyarrow distribution for PyTorch Frame.
        sys.path.extend(str(d) for d in (ROOT/".venv-autogluon/lib").glob("python3.12/site-packages"))
        run_model()
