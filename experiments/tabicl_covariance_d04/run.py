"""Compare class-specific and pooled covariance on each frozen TabICL regional support."""
import json
import os
from pathlib import Path
import subprocess
import sys

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from scipy.stats import multivariate_normal
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_crossed_region

TAG="tabicl_covariance_d04"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
VERSION="rank_first_tabicl_regional_covariance"
FLOOR=.001


def log_density(ask, mean, covariance):
    chol=np.linalg.cholesky(covariance)
    delta=solve_triangular(chol,(ask-mean).T,lower=True,check_finite=False)
    logpdf=-.5*(np.sum(delta*delta,axis=0)+2*np.sum(np.log(np.diag(chol)))+ask.shape[1]*np.log(2*np.pi))
    test=np.linspace(0,len(ask)-1,min(5,len(ask)),dtype=int)
    np.testing.assert_allclose(logpdf[test],multivariate_normal.logpdf(ask[test],mean=mean,cov=covariance),rtol=1e-9,atol=1e-5)
    return logpdf


def native(coords, labels, ask):
    fit=[LedoitWolf(store_precision=False).fit(coords[labels==c]) for c in (0,1)]
    covs=np.stack([m.covariance_ for m in fit])
    means=np.stack([m.location_ for m in fit])
    count=np.bincount(labels,minlength=2)
    assert np.min(count)>1 and np.all(np.linalg.eigvalsh(covs)>0)
    shared=np.average(covs,axis=0,weights=count)
    prior=count/count.sum()
    def probability(matrices):
        scores=[np.log(prior[c])+log_density(ask,means[c],matrices[c]) for c in (0,1)]
        return expit(scores[1]-scores[0])
    return probability([shared,shared]),probability(covs),means,covs,shared,count,[m.shrinkage_ for m in fit]


def forecast(tag,ids,y,champion):
    cache=ART/"tabicl_hierarchical_regions_d04"/f"{tag}_geometry.npz"
    source=ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz"
    if not cache.is_file():
        subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",str(ROOT/"experiments/tabicl_hierarchical_regions_d04/worker.py"),tag,"geometry"],check=True)
    with np.load(cache) as pc,np.load(source) as orig:
        assert pc["source_hash"].item()==sha256(source)
        t,q,assignment,supports=(orig[k] for k in ("train","query","assign","support"))
        np.testing.assert_array_equal(pc["train"],t)
        np.testing.assert_array_equal(pc["q"],q)
        np.testing.assert_array_equal(pc["parent"],assignment)
        np.testing.assert_array_equal(pc["anchor"],orig["anchor"])
        np.testing.assert_array_equal(pc["ids"],ids[q])
        assert pc["native_hash"].item()=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
        reduced=pc["coords"]
    assert reduced.shape==(len(t)+len(q),32) and np.isfinite(reduced).all()
    assert not np.intersect1d([i[:4] for i in ids[t]], [i[:4] for i in ids[q]]).size
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as d:
        np.testing.assert_array_equal(ids,d["ids"])
        if tag=="full":
            np.testing.assert_array_equal(t,np.arange(len(y)))
            np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
        else:
            k=int(tag[-1]); folds=d["folds"][0,:len(y)]; hold=d["reserved"][:len(y)]
            np.testing.assert_array_equal(t,np.flatnonzero((folds!=k)&~hold))
            assert np.all(folds[q]==k)
    assert np.all(np.diff(t)>0)
    data={k:[] for k in ("means","covariances","shared","counts","shrinkage")}
    lda,qda=np.full(len(q),np.nan),np.full(len(q),np.nan)
    for c,support in enumerate(supports):
        loc=np.searchsorted(t,support)
        np.testing.assert_array_equal(t[loc],support)
        assert len(support)==len(np.unique(support))==2048
        mask=assignment==c
        target=reduced[len(t):][mask]
        assert len(target)>0
        a,b,*parameters=native(reduced[loc],y[support],target)
        lda[mask],qda[mask]=a,b
        for key,val in zip(data,parameters):
            data[key].append(val)
    assert np.isfinite(lda).all() and np.isfinite(qda).all()
    a,b=(np.clip(v,FLOOR,1-FLOOR) for v in (lda,qda))
    pred=replay(champion[q],a,b,.5,1e-7)
    path=OUT/f"{tag}.npz"
    np.savez_compressed(path,ids=ids[q],query=q,source_ids=ids[supports],assignment=assignment,
                        raw_lda=lda,raw_qda=qda,lda=a,qda=b,champion=champion[q],proposal=pred,
                        coords_sha=sha256(cache),support_sha=sha256(source),**data)
    return q,a,b,pred,dict(support_sha256=sha256(source),geometry_sha256=sha256(cache),
                           clipped_lda=int(((a!=lda)).sum()),clipped_qda=int(((b!=qda)).sum()),
                           region_class_counts=np.array(data["counts"]).tolist(),shrinkage=np.array(data["shrinkage"]).tolist())


def evaluate(y,lda,qda,champ,proposed):
    return dict(native_qda_vs_lda=comparison(y,lda,qda),transfer_vs_59326492=comparison(y,champ,proposed))


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    report=dict(reference="59326492",method="Use the identical label-aware anchor features, 32 train-only principal components, six query routes and six 2048-row supports of 59326492. All train and query embeddings came from the same query path before row target injection. Within each region keep empirical category means and priors fixed. Estimate each class covariance by Ledoit-Wolf. The LDA comparator pools the two matrices by training class counts. The QDA uses the same class means and a distinct regularized covariance per class. Both are Gaussian with normalized determinants and both probabilities are clipped to [.001,.999] before adding half the QDA-minus-LDA log odds to the champion.",
                gate="Require a positive difference in pooled threshold accuracy in both native and transferred forecasts after folds 4 and 0, and again across five folds, before full fit. No fit or threshold tuning on a query fold.",folds={})
    lda,qda,pred=(np.full(n,np.nan) for _ in range(3))
    for k in (4,0,1,2,3):
        q,a,b,p,audit=forecast(f"fold{k}",ids,y,champ)
        lda[q],qda[q],pred[q]=a,b,p
        observed=np.isfinite(pred)
        report["folds"][str(k)]=dict(**audit,**evaluate(y[q],a,b,champ[q],p))
        report["combined"]=evaluate(y[observed],lda[observed],qda[observed],champ[:n][observed],pred[observed])
        if k==3:
            np.testing.assert_array_equal(known,observed)
        report["status"]="retired" if k in (0,3) and min(row["net"] for row in report["combined"].values())<=0 else "running"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,{name:v["net"] for name,v in report["combined"].items()},report["status"],flush=True)
        if report["status"]=="retired":
            return
    q,a,b,p,audit=forecast("full",ids,y,champ)
    report["status"]="frozen";report["full"]=audit
    freeze(ids[q],champ[q],a,b,p,report,version=VERSION)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
