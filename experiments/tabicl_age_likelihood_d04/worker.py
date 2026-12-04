"""Fit matched classification priors, direct controls, or a class-conditional age CDF."""
import os
from pathlib import Path
import resource
import sys
from time import monotonic

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_binary_reg_d04 import run as regression
from experiments.tabicl_row_representation_d03 import run as classifier
from kaggle_workflow import sha256

TAG="tabicl_age_likelihood_d04"
OUT=ROOT/"artifacts"/TAG
CLF_HASH="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
HYPOTHESIS="HypotheticalTransport"


def mass(model, frame, age):
    scaler=model.y_scaler_
    scale=lambda v: scaler.transform(v.reshape(-1,1)).ravel()
    floor=np.full(len(age),-.5)
    thresholds=[scale(v) for v in (floor,np.maximum(age-2.5,floor),age+2.5)]
    all_cdfs=[]
    all_means=[]

    def capture(module,args,distribution):
        quantiles=distribution.quantiles
        assert quantiles.shape[1:]==(len(age),999)
        cdfs=[]
        for cut in thresholds:
            tensor=torch.as_tensor(cut,dtype=quantiles.dtype,device=quantiles.device)
            cdfs.append(distribution.cdf(tensor.expand_as(quantiles[...,0])).detach().numpy())
        all_cdfs.append(np.stack(cdfs,axis=-1))
        all_means.append(quantiles.mean(-1).detach().numpy())
    hook=model.model_.quantile_dist.register_forward_hook(capture)
    try:
        means=model.predict(frame,output_type="mean")
    finally:
        hook.remove()
    native=np.concatenate(all_means,axis=0)
    reconstructed=scaler.inverse_transform(native.reshape(-1,1)).reshape(native.shape).mean(axis=0)
    np.testing.assert_allclose(reconstructed,means,rtol=1e-6,atol=3e-5)
    cdfs=np.concatenate(all_cdfs,axis=0).astype(float)
    assert cdfs.shape==(4,len(frame),3)
    assert np.isfinite(cdfs).all() and np.min(cdfs)>=0 and np.max(cdfs)<=1
    assert (np.diff(cdfs,axis=-1)>=-1e-8).all()
    return cdfs,means


def run(tag, mode):
    start=monotonic()
    k="full" if tag=="full" else int(tag[-1])
    x,y,ids,support,q=read_rows(k)
    age=x.Age.to_numpy(float)
    visible=np.isfinite(age)
    np.testing.assert_array_equal(age[visible],np.round(age[visible]))
    assert (age[visible]>=0).all()
    t=support[visible[support]]
    a=q[visible[q]]
    no_age=x.drop(columns="Age")
    assert x.shape[1]==15 and no_age.shape[1]==14 and not any("age" in c.lower() for c in no_age)
    if mode in ("direct","prior"):
        assert sha256(classifier.four.WEIGHT)==CLF_HASH
        frame=x if mode=="direct" else no_age
        clf=classifier.estimator(4,False)
        clf.fit(frame.iloc[t],y[t])
        np.testing.assert_array_equal(clf.classes_, [0,1])
        p=clf.predict_proba(frame.iloc[a])[:,1].astype(float)
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        data=dict(p=p,columns=np.array(frame.columns,dtype=str),weight=CLF_HASH)
    elif mode=="likelihood":
        from tabicl import TabICLRegressor
        assert sha256(regression.WEIGHT)==regression.DIGEST
        model=TabICLRegressor(n_estimators=4, model_path=regression.WEIGHT,checkpoint_version=regression.NAME,
                              allow_auto_download=False, device="cpu", n_jobs=1,random_state=441,batch_size=1,
                              kv_cache=False,use_amp=False,use_fa3=False)
        train=no_age.iloc[t].assign(**{HYPOTHESIS:y[t].astype(int)})
        model.fit(train,age[t])
        exposures=[]
        predictions=[]
        for h in (0,1):
            chunks=[]
            estimates=[]
            for start_row in range(0,len(a),384):
                b=a[start_row:start_row+384]
                dist,mu=mass(model,no_age.iloc[b].assign(**{HYPOTHESIS:h}),age[b])
                chunks.append(dist)
                estimates.append(mu)
            exposures.append(np.concatenate(chunks,axis=1))
            predictions.append(np.concatenate(estimates))
        cdfs=np.stack(exposures,axis=0)
        avg=cdfs.mean(axis=1)
        support_mass=1-avg[:,:,0]
        assert np.min(support_mass)>0
        likelihood=(avg[:,:,2]-avg[:,:,1])/support_mass
        assert np.min(likelihood)>=0 and np.max(likelihood)<=1.
        data=dict(cdf=cdfs,mean=np.stack(predictions),likelihood=likelihood,columns=np.array(train.columns,dtype=str),
                  weight=regression.DIGEST,regression_scale=float(model.y_scaler_.scale_[0]),
                  regression_mean=float(model.y_scaler_.mean_[0]))
    else:
        raise ValueError(mode)
    path=OUT/f"{tag}_{mode}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,support=support,support_ids=ids[support],training=t,training_ids=ids[t],
                        allowed_query=q,query=a,ids=ids[a],age=age[a],training_age=age[t],
                        training_targets=y[t],members=4,seed=441,seconds=monotonic()-start,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,**data)
    tmp.replace(path)
    print(tag,mode,len(a),len(t),round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(sys.argv[1],sys.argv[2])
