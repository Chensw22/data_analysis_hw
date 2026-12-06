"""Score a discrete label twice using a shared frozen ICED joint-density context."""
import json
import os
from pathlib import Path
import resource
import sys
import time
import typing

from prepare import OUT, ROOT, REPORT, digest
sys.path[:0] = [str(OUT/"packages"), str(OUT/"upstream")]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
import torch
import torch.nn.modules.transformer as transformer

# The upstream code imports a typing annotation from a private PyTorch 2.5 namespace.
if not hasattr(transformer, "Optional"):
    transformer.Optional = typing.Optional
from src.model.iced import ICED
from src.model.encoders import Linear
from src.configs import GMMConfig


def load():
    ref = json.loads((REPORT/"release.json").read_text())
    assert digest(OUT/"inference_delta.npz") == ref["inference_delta_sha256"]
    assert digest(OUT/"upstream/checkpoints/tabicl/tabicl-classifier-v2-20260212.ckpt") == ref["encoder_sha256"]
    for name, value in ref["sources"].items():
        assert digest(OUT/"upstream"/name) == value
    cfg = GMMConfig()
    os.chdir(OUT/"upstream")
    model = ICED(Linear(512,cfg.embed_dim,replace_nan_by_zero=True),cfg.embed_dim,cfg.n_head,
                 cfg.hid_dim,cfg.n_layers,cfg.dropout,efficient_eval_masking=True,input_dim=cfg.dim)
    state = model.state_dict()
    with np.load(OUT/"inference_delta.npz") as z:
        assert len(state) == ref["keys_in_author_state"]
        assert set(state) == set(z.files) | set(ref["identical_encoder_keys"])
        assert not set(z.files).intersection(ref["identical_encoder_keys"])
        for name in z.files:
            v = torch.from_numpy(z[name])
            assert v.shape == state[name].shape and v.dtype == state[name].dtype
            state[name].copy_(v)
    return model.eval()


def synthetic():
    rng = np.random.default_rng(62061)
    def sample(n):
        y = rng.permutation(np.tile([0,1],n//2))
        a = rng.normal(size=(n,2))
        a[:,0] += 1.5*(2*y-1)
        return a,y
    train, y = sample(96)
    ask, truth = sample(128)
    return train, y, ask, truth, dict(bayes_correct=int(((ask[:,0]>=0)==truth).sum()),
        bayes_auc=float(roc_auc_score(truth,3*ask[:,0])))


def real():
    df = pd.read_csv(ROOT/"data/official/train.csv")
    with np.load(ROOT/"artifacts/booking_surname_origin_d05/fold4_refit_tree.npz") as z:
        support,held=z["t"],z["q"]
        np.testing.assert_array_equal(z["ids"],df.PassengerId.to_numpy()[held])
    groups=df.PassengerId.str[:4].to_numpy()
    assert not np.intersect1d(groups[support],groups[held]).size
    spend=["RoomService","Spa","VRDeck","FoodCourt","ShoppingMall"]
    valid=df[["Age","CryoSleep",*spend]].notna().all(1).to_numpy()
    y=df.Transported.to_numpy(int)
    rng=np.random.default_rng(62062)
    def unique(pool):
        order=rng.permutation(pool[valid[pool]])
        _,first=np.unique(groups[order],return_index=True)
        return order[np.sort(first)]
    t=unique(support)
    t=rng.permutation(np.r_[t[y[t]==0][:48],t[y[t]==1][:48]])
    q=unique(held)[:128]
    continuous=np.column_stack([df.Age,np.log1p(df[spend[:3]].sum(1,min_count=3)),
                                np.log1p(df[spend[3:]].sum(1,min_count=2))])
    continuous=(continuous-continuous[t].mean(0))/continuous[t].std(0).clip(1e-6)
    cryo=df.CryoSleep.astype("boolean").fillna(False).to_numpy(int)
    x=np.column_stack([continuous,np.eye(2)[cryo]])
    assert np.isfinite(x[np.r_[t,q]]).all()
    return x[t],y[t],x[q],y[q],dict(train_ids=df.PassengerId.iloc[t].tolist(),query_ids=df.PassengerId.iloc[q].tolist())


def energies(model,x,y,q,reverse=False):
    context=np.column_stack([x,np.eye(2)[y]])
    query=np.column_stack([np.repeat(q,2,axis=0),np.tile(np.eye(2),(len(q),1))])
    if reverse:
        query=query[::-1].copy()
    with torch.inference_mode():
        a=torch.from_numpy(context.astype("float32")).unsqueeze(1)
        b=torch.from_numpy(query.astype("float32")).unsqueeze(1)
        answer=model(a,b).cpu().numpy().ravel()
    if reverse:
        answer=answer[::-1]
    assert np.isfinite(answer).all()
    return answer.reshape(-1,2)


def stats(y,z):
    d=z[:,1]-z[:,0]
    probability=expit(d.astype(float))
    return dict(rows=len(y),correct=int(((d>=0)==y).sum()),accuracy=float(((d>=0)==y).mean()),
                auc=float(roc_auc_score(y,d)), uncalibrated_log_loss=float(log_loss(y,probability)))


def main():
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=load()
    result={}
    packet={}
    for name,build in (("synthetic",synthetic),("real",real)):
        x,y,q,truth,info=build()
        assert y.sum()==len(y)//2 and len(y)==96 and len(q)==128
        sham=np.random.default_rng(62063).permutation(y)
        part=dict(table=info,ones=int(truth.sum()),context_ones=int(y.sum()),
                  prior=stats(truth,np.zeros((len(q),2))))
        for tag,labels in (("true",y),("shuffled",sham)):
            e=np.vstack([energies(model,x,labels,q[k:k+8]) for k in range(0,len(q),8)])
            val=stats(truth,e)
            reversed_e=energies(model,x,labels,q[:8],True)
            repeated_e=energies(model,x,labels,q[:8])
            solo_e=energies(model,x,labels,q[:1])
            changes=[float(np.max(abs(a-b))) for a,b in ((e[:8],reversed_e),(e[:8],repeated_e),(e[:1],solo_e))]
            val.update(reversed_max_score_difference=changes[0],repeated_max_score_difference=changes[1],
                       standalone_pair_max_score_difference=changes[2],
                       checks_within_1e_4=bool(max(changes)<=1e-4))
            packet[name+"_"+tag]=e
            part[tag]=val
        packet[name+"_truth"]=truth
        result[name]=part
    with (REPORT/"paired_scores.npz").open("wb") as stream:
        np.savez_compressed(stream,**packet)
    result.update(torch_version=str(torch.__version__),tabicl_version="2.1.1",torch_threads=torch.get_num_threads(),
                  source_sha256=digest(Path(__file__)),protocol_sha256=digest(REPORT/"protocol.json"),
                  packet_sha256=digest(REPORT/"paired_scores.npz"),elapsed_seconds=time.monotonic()-start,
                  kernel_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    for s in ("synthetic","real"):
        print(s,[(tag,result[s][tag]["correct"],round(result[s][tag]["auc"],3)) for tag in ("true","shuffled","prior")])
    print("RSS GiB",result["kernel_peak_rss_bytes"]/2**30)


if __name__=="__main__":
    main()
