"""Give six fixed Causilo regions a common training-fold empirical rank scale."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_eight_region

STUDY = "causilo_regional_ecdf_d04"
OUT = ART/STUDY
REPORT = ROOT/"reports"/STUDY
OLD = ART/"causilo_four_member_context_d02"
EIGHT = ART/"causilo_eight_context_members_d03"
RELEASE = ART/"causilo_d02"
DESIGN = ART/"dec02_three_action_repair_policy/design.npz"
FIELDS = ("Age","CabinNumber","RoomService","FoodCourt","ShoppingMall","Spa","VRDeck","TotalPaid")


def percentile(original, train):
    positive = original>0
    values = np.sort(original[train][positive[train]])
    result = original.copy()
    if not len(values):
        result[positive] = np.nan
        return result
    q = original[positive]
    lo = values.searchsorted(q,side="left")
    hi = values.searchsorted(q,side="right")
    # The two pseudo-endpoints keep previously unseen positive amounts above zero.
    result[positive] = (lo + hi + 1)/(2*(len(values)+1))
    return result


def transform(features, train):
    scaled = features.copy()
    for name in FIELDS:
        original = features[name].to_numpy(float)
        assert np.nanmin(original)>=0
        result = percentile(original,train)
        np.testing.assert_array_equal(result==0,original==0)
        np.testing.assert_array_equal(np.isnan(result),np.isnan(original))
        scaled[name] = result
    return scaled


def cached(fold,region,ids,y):
    name = f"fold{fold}_cluster{region}.npz"
    path = OLD/name
    with np.load(path) as fixed, np.load(EIGHT/name) as old:
        support, query, original = fixed["train"],fixed["query"],old["p"]
        np.testing.assert_array_equal(query, old["q"])
        np.testing.assert_array_equal(ids[query], old["ids"])
        assert sha256(path) == str(old["source_sha256"])
    with np.load(OUT/name) as model:
        np.testing.assert_array_equal(ids[query],model["query_ids"])
        np.testing.assert_array_equal(ids[support],model["support_ids"])
        np.testing.assert_array_equal(y[support],model["labels"])
        assert str(model["original_sha256"])==sha256(EIGHT/name)
        p = model["p"]
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        return query,original,p


def worker(fold,region):
    import torch
    from experiments.lightpfn_d02.run import load_manifest
    sys.path.insert(0,str(RELEASE/"packages"))
    from causilo import CausiloClassifier
    from causilo.v1_5.data.feature_views import FeatureViews
    from causilo.v1_5.data.ensemble import feature_view_order
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    x,y,bookings,ids=load_manifest()
    with np.load(DESIGN) as d:
        np.testing.assert_array_equal(d["ids"],ids)
        train = np.flatnonzero(~d["reserved"][:len(y)] & (d["folds"][0,:len(y)]!=fold))
    name = f"fold{fold}_cluster{region}.npz"
    with np.load(OLD/name) as prior:
        t,q = prior["train"],prior["query"]
    assert len(t)==len(np.unique(t))==2048 and np.isin(t,train).all()
    assert not np.intersect1d(bookings[train],bookings[q]).size
    scaled=transform(x,train)
    with np.load(EIGHT/name) as reference:
        np.testing.assert_array_equal(reference["q"],q)
        assert sha256(OLD/name)==str(reference["source_sha256"])
    assert feature_view_order(8,8)==(0,0,0,0,1,1,2,2)
    differences=[]
    for table in (x,scaled):
        _, views = FeatureViews.fit_transform(table.iloc[t][list(FIELDS)].to_numpy(float))
        differences.append(views)
    maximum = [float(np.nanmax(np.abs(a-b))) for a,b in zip(*differences)]
    assert max(maximum[:2])>0
    p=np.zeros(len(q),dtype=float)
    started=time.monotonic()
    if len(q):
        model=CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",device="cpu",n_estimators=8,
                                random_state=441,max_context=2048,use_kv_cache=True)
        model.fit(scaled.iloc[t],y[t])
        for offset in range(0,len(q),64):
            rows=q[offset:offset+64]
            p[offset:offset+len(rows)]=model.predict_proba(scaled.iloc[rows])[:,1]
    tmp=(OUT/name).with_suffix(".tmp.npz")
    np.savez_compressed(tmp, query_ids=ids[q],support_ids=ids[t],labels=y[t],preprocessing_ids=ids[train],
                        p=p,seconds=time.monotonic()-started,native_view_max_change=maximum,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                        original_sha256=sha256(EIGHT/name))
    tmp.replace(OUT/name)
    print(name,len(t),len(q),round(time.monotonic()-started,1),maximum,flush=True)


def run():
    ids,y,current,known,late=load_eight_region()
    with np.load(DESIGN) as d:
        np.testing.assert_array_equal(ids,d["ids"])
        folds=d["folds"][0,:len(y)]
    pin=json.loads((RELEASE/"pin.json").read_text())
    fingerprint=next(record["lfs"]["oid"] for record in pin if record["path"]=="classifier/model.safetensors")
    assert fingerprint==sha256(RELEASE/"model.safetensors")
    evidence=dict(source_ref="59325896",fields=FIELDS,members=8,seed=441,checkpoint_sha256=fingerprint,
                  method="Transform only positive values to midrank percentiles relative to all eligible training passengers in each outer fold. Keep zeros and missing entries; route original queries to the same six original 2048-person supports. Keep the ordinary denominator and all other model contributions fixed. Replace only the native eight-member regional probabilities in the existing half-strength contrast.",
                  pilot_folds=[4,0],folds={})
    peak_mib=0.
    baseline,adjusted,original,ranked=(np.full(len(y),np.nan) for _ in range(4))
    for fold in (4,0):
        for region in range(6):
            path=OUT/f"fold{fold}_cluster{region}.npz"
            if not path.exists():
                subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",str(Path(__file__).resolve()),
                                "--fold",str(fold),"--region",str(region)],check=True)
            q,raw,after=cached(fold,region,ids,y)
            with np.load(path) as z:
                peak_mib=max(peak_mib,float(z["peak_mib"]))
            assert known[q].all() and np.all(folds[q]==fold) and np.isnan(original[q]).all()
            original[q],ranked[q]=raw,after
        q=np.flatnonzero(known & (folds==fold))
        assert np.isfinite(original[q]).all()
        baseline[q]=current[q]
        adjusted[q]=replay(current[q],original[q],ranked[q],.5,1e-7)
        evidence["folds"][fold]=dict(native=comparison(y[q],original[q],ranked[q]),
                                     champion=comparison(y[q],baseline[q],adjusted[q]))
        used=np.isfinite(adjusted)
        evidence["pilot"]=dict(native=comparison(y[used],original[used],ranked[used]),
                               champion=comparison(y[used],baseline[used],adjusted[used]))
        evidence["status"]="pilot_complete" if fold==0 else "running"
        evidence["peak_worker_rss_mib"]=peak_mib
        if fold==0 and evidence["pilot"]["champion"]["net"]<=0:
            evidence["status"]="retired"
        if fold==0 and evidence["pilot"]["champion"]["net"]>0:
            from scored_context_incumbent import load_crossed_region
            crossed_ids,truth,crossed,crossed_known,_=load_crossed_region()
            for left,right in ((crossed_ids,ids),(truth,y),(crossed_known,known)):
                np.testing.assert_array_equal(left,right)
            second=replay(crossed[:len(y)],original,ranked,.5,1e-7)
            evidence["same_delta_on_59326492"]={
                tag:comparison(y[m],crossed[:len(y)][m],second[m])
                for tag,m in (("both",used),("fold4",used & (folds==4)),("fold0",used & (folds==0)))}
        (REPORT/"results.json").write_text(json.dumps(evidence,indent=2)+"\n")
        print(fold,evidence["folds"][fold],flush=True)
    np.savez_compressed(OUT/"pilot.npz",ids=ids[:len(y)][used],y=y[used],champion=baseline[used],
                        modified=adjusted[used],local_native=original[used],local_scaled=ranked[used])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fold",type=int)
    parser.add_argument("--region",type=int)
    args=parser.parse_args()
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(2 if args.fold is not None else 1):
        if args.fold is None:
            run()
        else:
            # Lock before importing torch so queued processes do not hold the model.
            with (ART/"causilo_regional_fit.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                worker(args.fold,args.region)
