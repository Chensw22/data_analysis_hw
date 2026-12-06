"""Booking-disjoint calibration and historical evaluation of ICED paired energies."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

from run import OUT, ROOT, REPORT, digest, energies, load
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
import torch
from torch.nn import functional as F
from tabicl import InferenceConfig
from tabicl._model.kv_cache import KVCache


def features():
    tr=pd.read_csv(ROOT/"data/official/train.csv")
    te=pd.read_csv(ROOT/"data/official/test.csv")
    y=tr.pop("Transported").to_numpy(int)
    df=pd.concat([tr,te],ignore_index=True)
    fees=["RoomService","Spa","VRDeck","FoodCourt","ShoppingMall"]
    continuous=np.column_stack([df.Age,np.log1p(df[fees[:3]].sum(axis=1,min_count=3)),
                                np.log1p(df[fees[3:]].sum(axis=1,min_count=2))])
    cryo=df.CryoSleep.astype("boolean")
    category=np.where(cryo.isna(),2,cryo.fillna(False).to_numpy(int))
    ids=df.PassengerId.to_numpy(str)
    return ids,y,ids.astype("U4"),continuous,np.eye(3)[category]


def encode(c,cat,support):
    m=np.nanmean(c[support],axis=0)
    sd=np.nanstd(c[support],axis=0).clip(1e-6)
    v=(c-m)/sd
    return np.column_stack([np.nan_to_num(v),~np.isfinite(c),cat]).astype("float32")


MANIFEST_NUMERIC=["Age","CabinNumber","RoomService","FoodCourt","ShoppingMall","Spa","VRDeck","TotalPaid","BookingSize"]
MANIFEST_STATES={"HomePlanet":["Earth","Europa","Mars"],"CryoSleep":["False","True"],
              "Destination":["TRAPPIST-1e","55 Cancri e","PSO J318.5-22"],"VIP":["False","True"],
              "Deck":list("ABCDEFGT"),"Side":["P","S"]}


def manifest_features():
    from experiments.lightpfn_d02.run import load_manifest
    frame,y,_,ids=load_manifest()
    numeric=MANIFEST_NUMERIC
    codebook=MANIFEST_STATES
    c=frame[numeric].to_numpy(dtype=float).copy()
    c[:,2:8]=np.log1p(c[:,2:8])
    assert set(frame.columns)==set(numeric)|set(codebook)
    blocks=[]
    for name,states in codebook.items():
        values=frame[name].astype("string").fillna("?")
        states=[*states,"?"]
        mapping={state:i for i,state in enumerate(states)}
        codes=values.map(mapping)
        assert codes.notna().all()
        blocks.append(np.eye(len(states),dtype="float32")[codes.to_numpy(int)])
    return ids,y,ids.astype("U4"),c,np.column_stack(blocks)


def encode_manifest(c,cat,support):
    assert np.isfinite(c[:,-1]).all()
    m=np.nanmean(c[support],axis=0)
    sd=np.nanstd(c[support],axis=0).clip(1e-6)
    result=np.column_stack([np.nan_to_num((c-m)/sd),~np.isfinite(c[:,:-1]),cat]).astype("float32")
    assert result.shape[1]+2==45
    return result


def layout(tag,ids,y,groups,cap):
    path=ROOT/"artifacts/tabicl_hierarchical_regions_d04"/f"{tag}_geometry.npz"
    with np.load(path) as z:
        t,q,anchor=z["train"],z["q"],z["anchor"]
        np.testing.assert_array_equal(z["ids"],ids[q])
    assert len(anchor)==2048 and len(np.unique(anchor))==2048 and np.isin(anchor,t).all()
    assert not np.intersect1d(groups[t],groups[q]).size
    if cap<2048:
        rng=np.random.default_rng(62064)
        s=np.concatenate([rng.permutation(anchor[y[anchor]==v])[:cap//2] for v in (0,1)])
        s=np.sort(s)
    else:
        s=anchor
    assert len(s)==cap
    cal=t[~np.isin(groups[t],groups[s])]
    return t,q,s,cal


def null_labels(y,g,seed):
    rng=np.random.default_rng(seed)
    sham=y.copy()
    perm=np.argsort(g,kind="stable")
    bks=np.split(perm,np.flatnonzero(np.diff(g[perm].astype(int)))+1)
    for n in np.unique([len(b) for b in bks]):
        dest=np.stack([b for b in bks if len(b)==n])
        donor=dest[rng.permutation(len(dest))]
        sham[dest]=y[donor]
    np.testing.assert_array_equal(np.bincount(sham),np.bincount(y))
    return sham


def project(att,x):
    width=x.shape[-1]//att.num_heads
    return x.view(-1,att.num_heads,width).transpose(0,1).unsqueeze(0).contiguous()


def residual(layer,x,attention):
    x=layer.norm1(x+layer.dropout1(attention))
    return layer.norm2(x+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))))


class Context:
    """Cache support-only columns and K/V projections of the unchanged density head."""
    def __init__(self,model,x,y):
        self.model=model
        self.cache=KVCache()
        self.cfg=InferenceConfig()
        base=model.icl_encoder.model
        data=torch.from_numpy(np.column_stack([x,np.eye(2)[y]]).astype("float32"))[None]
        emb=base.col_embedder.forward_with_cache(data,self.cache,
                    y_train=torch.zeros((1,len(x))),store_cache=True,mgr_config=self.cfg.COL_CONFIG)
        if x.shape[1]>16:
            # Row interactions mix fields within one passenger. Smaller independent row
            # blocks bound memory while preserving all columns and every support row.
            representations=torch.cat([base.row_interactor(chunk,mgr_config=self.cfg.ROW_CONFIG)
                                       for chunk in emb.split(128,dim=1)],dim=1)
        else:
            representations=base.row_interactor(emb,mgr_config=self.cfg.ROW_CONFIG)
        ctx=model.encoder(representations.transpose(0,1))
        self.kv=[]
        assert model.input_ln is None and model.transformer_encoder.norm is None
        for layer in model.transformer_encoder.layers:
            assert not layer.pre_norm and not layer.self_attn.batch_first and not layer.training
            att=layer.self_attn
            qs,ks,vs=F.linear(ctx,att.in_proj_weight,att.in_proj_bias).chunk(3,dim=-1)
            key,val=project(att,ks),project(att,vs)
            self.kv.append((key,val))
            ctx=residual(layer,ctx,self.attention(att,project(att,qs),key,val))

    @staticmethod
    def attention(att,queries,key,val):
        a=F.scaled_dot_product_attention(queries,key,val,dropout_p=0.)
        reduced=a.squeeze(0).transpose(0,1).reshape(-1,1,att.embed_dim)
        return att.out_proj(reduced)

    def pairs(self,x):
        rows=np.column_stack([np.repeat(x,2,axis=0),np.tile(np.eye(2),(len(x),1))]).astype("float32")
        base=self.model.icl_encoder.model
        emb=base.col_embedder.forward_with_cache(torch.from_numpy(rows)[None],self.cache,
                            use_cache=True,store_cache=False,mgr_config=self.cfg.COL_CONFIG)
        q=self.model.encoder(base.row_interactor(emb,mgr_config=self.cfg.ROW_CONFIG).transpose(0,1))
        for layer,(key,val) in zip(self.model.transformer_encoder.layers,self.kv,strict=True):
            att=layer.self_attn
            qs=F.linear(q,att.in_proj_weight[:att.embed_dim],att.in_proj_bias[:att.embed_dim])
            q=residual(layer,q,self.attention(att,project(att,qs),key,val))
        return self.model.decoder(q).reshape(-1,2).numpy().copy()


def probe(model,tag,data,transform,report_dir):
    ids,y,g,c,cat=data
    result={}
    for cap in (256,512):
        t,q,s,cal=layout(tag,ids,y,g,cap)
        x=transform(c,cat,s)
        start=time.monotonic()
        cache=Context(model,x[s],y[s])
        built=time.monotonic()
        p=cache.pairs(x[q[:128]])
        seconds=time.monotonic()-built
        ordinary=energies(model,x[s],y[s],x[q[:4]])
        contiguous=cache.pairs(x[q[:4]])
        d=float(np.max(abs(ordinary-contiguous)))
        batch_difference=float(np.max(abs(p[:4]-contiguous)))
        assert d<1e-3 and batch_difference<1e-3, (d,batch_difference)
        result[str(cap)]=dict(build_seconds=built-start,query_128_seconds=seconds,original_max_difference=d,
                              batch_max_difference=batch_difference,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(cap,result[str(cap)],flush=True)
        del cache
    (report_dir/"crossfit_resource_probe.json").write_text(json.dumps(result,indent=2)+"\n")


def calibrate(energy,y,prior):
    a=np.asarray(energy[:,1]-energy[:,0],dtype=float)
    mu,sd=a.mean(),max(1e-8,a.std())
    z=(a-mu)/sd
    weights=np.where(y,prior/y.mean(),(1-prior)/(1-y.mean()))
    def objective(theta):
        intercept,beta=theta
        h=intercept+beta*z
        p=expit(h)
        return ((weights*(np.logaddexp(0,h)-y*h)).mean()+.005*beta**2,
                np.array([(weights*(p-y)).mean(),(weights*(p-y)*z).mean()+.01*beta]))
    opt=minimize(objective,[np.log(prior/(1-prior)),0.],method="L-BFGS-B",jac=True,
                 options={"ftol":1e-13,"gtol":1e-9})
    assert opt.success
    bias,slope=opt.x
    assert abs(np.average(expit(bias+slope*z),weights=weights)-prior)<1e-5
    return dict(mean=mu,sd=sd,bias=bias,slope=slope,prior=prior,rows=len(y))


def calibrated(e,fit):
    d=e[:,1].astype(float)-e[:,0].astype(float)
    return expit(fit["bias"]+fit["slope"]*(d-fit["mean"])/fit["sd"])


def fold(model,tag,ids,y,g,continuous,cat,*,transform,report_dir,out_dir,rows=None):
    proto=digest(report_dir/"crossfit_protocol.json")
    t,q,s,cal=layout(tag,ids,y,g,2048) if rows is None else rows
    dest=out_dir/f"{tag}_calibrated.npz"
    if dest.exists():
        with np.load(dest) as z:
            for key,v in (("q",q),("t",t),("s",s),("cal",cal),("ids",ids[q]),("protocol",proto)):
                np.testing.assert_array_equal(z[key],v)
        return
    start=time.monotonic()
    ix=np.r_[cal,q]
    x=transform(continuous,cat,s)
    seed=62065+(5 if tag=="full" else int(tag[-1]))
    shuffled=null_labels(y[s],g[s],seed)
    all_e,all_p,measures=[],[],[]
    for arm,labels in (("true",y[s]),("shuffled",shuffled)):
        cache=Context(model,x[s],labels)
        energy=np.vstack([cache.pairs(x[ix[i:i+128]]) for i in range(0,len(ix),128)])
        assert np.isfinite(energy).all()
        # Four deterministic rows; original release uses the complete 2048-row support.
        check=energies(model,x[s],labels,x[q[:4]])
        diff=float(np.max(abs(check-energy[len(cal):len(cal)+4])))
        assert diff<1e-3, (tag,arm,diff)
        fit=calibrate(energy[:len(cal)],y[cal],float(y[t].mean()))
        pred=calibrated(energy[len(cal):],fit)
        fit.update(original_max_difference=diff)
        all_e.append(energy)
        all_p.append(pred)
        measures.append(fit)
        del cache
        print(tag,arm,"calibration",len(cal),"query",len(q),"max error",diff,flush=True)
    temp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp,ids=ids[q],q=q,t=t,s=s,cal=cal,labels=y[s],shuffled=shuffled,
                     energy=np.array(all_e),p=np.array(all_p),protocol=proto,calibration=json.dumps(measures),
                     seconds=time.monotonic()-start,kernel_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    temp.replace(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=["probe","historical","full",*[f"fold{k}" for k in range(5)]])
    parser.add_argument("--manifest",action="store_true",help="All 15 original manifest fields.")
    args=parser.parse_args()
    data=manifest_features() if args.manifest else features()
    transform=encode_manifest if args.manifest else encode
    out_dir=OUT/"manifest15" if args.manifest else OUT
    report_dir=REPORT/"manifest15" if args.manifest else REPORT
    out_dir.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        model=load()
        if args.tag=="probe":
            probe(model,"fold4",data,transform,report_dir)
        else:
            if args.tag=="full":
                assert json.loads((report_dir/"crossfit_results.json").read_text())["release_eligible"]
            for tag in (["fold4","fold0","fold1","fold2","fold3"] if args.tag=="historical" else [args.tag]):
                fold(model,tag,*data,transform=transform,report_dir=report_dir,out_dir=out_dir)
