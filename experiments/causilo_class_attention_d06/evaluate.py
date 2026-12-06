"""Booking-disjoint calibration of native logit responses to final-layer attention interventions."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.new_foundation_models_d05.run import design
from experiments.receipt_index_directions_d05.run import FEES, teacher
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/causilo_class_attention_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
ARMS = ("base", "real", "sham")
BASE_COLS = ("native_logit", "teacher_minus_native")
RESPONSE_COLS = ("slope", "curvature", "slope_x_clipped_logit", "curvature_x_clipped_logit")
CLIP = 1e-7


def percentiles(matrix):
    return np.quantile(matrix, [0, .5, 1], axis=0).T.tolist()


def fit(z, features, target, columns):
    n = len(target)
    center = features[:n].mean(0)
    scales = features[:n].std(0).clip(.1)
    x = np.column_stack([np.ones(len(z)), (features-center)/scales])
    train = x[:n]
    penalty = np.r_[1., np.full(len(columns), 12.)]
    def objective(b):
        eta = z[:n] + train @ b
        value = (np.logaddexp(0, eta) - target*eta).sum() + .5*(penalty*b) @ b
        return value, train.T @ (expit(eta)-target) + penalty*b
    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 300, "ftol": 1e-14, "gtol": 1e-8})
    assert result.success and np.max(abs(result.jac)) < 1e-3
    updated = z + x @ result.x
    raw_coef = result.x[1:] / scales
    raw_shift = result.x[0] - center @ raw_coef
    np.testing.assert_allclose(z + features @ raw_coef + raw_shift, updated, rtol=1e-11, atol=1e-10)
    return updated, {"columns": ["intercept", *columns], "coefficients": result.x.tolist(),
                     "center": center.tolist(), "scales": scales.tolist(), "gradient_max": float(abs(result.jac).max()),
                     "calibration_min_median_max": percentiles(features[:n]),
                     "query_min_median_max": percentiles(features[n:])}


def calibrate(native, teacher_p, labels):
    z = native[0]
    n = len(labels)
    assert native.shape == (5, len(teacher_p)) and 0 < n < len(z)
    assert np.isfinite(native).all() and np.isfinite(teacher_p).all() and np.all((teacher_p>=0)&(teacher_p<=1))
    context = np.column_stack([z, logit(teacher_p.clip(CLIP, 1-CLIP))-z])
    outputs, coefficients = [], {}
    for i, name in enumerate(ARMS):
        features, names = context, BASE_COLS
        if i:
            positive, negative = native[2*i-1:2*i+1]
            slope = (positive-negative)/2
            curve = (positive+negative)/2-z
            # The finite contrasts reconstruct both perturbed logits, including their signs.
            np.testing.assert_allclose(z+curve+slope, positive, rtol=2e-12, atol=1e-12)
            np.testing.assert_allclose(z+curve-slope, negative, rtol=2e-12, atol=1e-12)
            features = np.column_stack([context,slope,curve,slope*z.clip(-3,3),curve*z.clip(-3,3)])
            names = (*BASE_COLS,*RESPONSE_COLS)
        value, coefficients[name] = fit(z,features,labels,names)
        outputs.append(value)
    return np.stack(outputs), coefficients


def calibration_rows(t,s,ids):
    booking=ids.astype("U4")
    pool=t[~np.isin(booking[t],booking[s])]
    rng=np.random.default_rng(60419)
    candidates=rng.permutation(pool)
    _,first=np.unique(booking[candidates],return_index=True)
    return np.sort(rng.permutation(candidates[first])[:1024])


def evaluate_fold(tag, ids, y, incumbent, permute_cell):
    t,q,s,source=design(tag,ids,y)
    path=OUT/f"{tag}.npz"
    packet_hash=sha256(path)
    checked=json.loads((REPORT/f"{tag}_native.json").read_text())
    assert checked["sha256"]==packet_hash and 0<=checked["dense_error"]<2e-5
    assert len(checked["public_attention_errors"])==5 and max(checked["public_attention_errors"])<2e-5
    with np.load(path) as z:
        cal=z["cal"]
        ask=np.r_[cal,q]
        for key,value in (("s",s),("q",q),("labels",y[s]),("support",ids[s]),("ids",ids[ask]),("source",sha256(source)),
                          ("protocol",sha256(PROTOCOL))):
            np.testing.assert_array_equal(z[key],value)
        assert len(s)==2048 and np.unique(cal).size==len(cal) and np.isin(cal,t).all()
        groups=ids.astype("U4")
        assert len(np.unique(groups[cal]))==len(cal) and not np.isin(groups[cal],groups[np.r_[s,q]]).any()
        np.testing.assert_array_equal(cal,calibration_rows(t,s,ids))
        actual=y[s].astype(bool)
        shuffled=actual.copy()
        group=permute_cell[s]
        rng=np.random.default_rng(61552)
        for k in np.unique(group):
            inside=group==k
            shuffled[inside]=rng.permutation(actual[inside])
        np.testing.assert_array_equal(z["sham"],shuffled)
        assert checked["shuffled_label_changes"]==int((actual!=shuffled).sum()) and not np.isin(groups[t],groups[q]).any()
        assert (checked["support_rows"],checked["calibration_rows"],checked["held_rows"])==(len(s),len(cal),len(q))
        native=z["logits"].astype(float)
    raw,hashes=teacher(tag,ids,t,q)
    assert raw.shape==(len(t)+len(q),) and len(np.unique(np.r_[t,q]))==len(t)+len(q)
    by_row=np.full(len(ids),np.nan)
    by_row[np.r_[t,q]]=raw
    teacher_p=by_row[ask]
    np.testing.assert_array_equal(teacher_p[len(cal):],raw[len(t):])
    values, coefs=calibrate(native,teacher_p,y[cal])
    calibrated=values[:,len(cal):]
    base=incumbent[q] if tag.startswith("fold") else references(tag,ids,y,incumbent)["four_model"]
    baseline_odds=logit(base.clip(CLIP,1-CLIP))
    transferred=expit(baseline_odds+.25*(calibrated[1:]-calibrated[0]))
    probs=np.vstack([expit(native[0,len(cal):]),expit(calibrated),base,transferred])
    assert probs.shape==(7,len(q)) and np.isfinite(probs).all()
    details={"source_sha256":sha256(source),"native_packet_sha256":packet_hash,"teacher_sha256":hashes.tolist(),
             "author_replay":checked,"support":len(s),"calibration":len(cal),"queries":len(q),"response_order":["ordinary","real_x3","real_div3","sham_x3","sham_div3"],
             "native_logit_ranges_calibration":percentiles(native[:,:len(cal)].T),
             "native_logit_ranges_held":percentiles(native[:,len(cal):].T),"fits":coefs}
    dest=OUT/f"{tag}_readout.npz"
    tmp=dest.with_suffix(".tmp.npz")
    with tmp.open("wb") as f:
        np.savez_compressed(f,s=s,cal=cal,q=q,ids=ids[ask],teacher=teacher_p,calibration_labels=y[cal],
                            params=json.dumps(coefs),native_logit=values,probs=probs,
                            names=("raw","base","real","sham","parents","transfer_real","transfer_sham"),
                            native_source=packet_hash,protocol=sha256(PROTOCOL))
    tmp.replace(dest)
    with np.load(dest) as z:
        np.testing.assert_array_equal(z["ids"],ids[ask])
        np.testing.assert_array_equal(z["probs"],probs)
    details["readout_sha256"]=sha256(dest)
    return q,probs,details


def metrics(y,p):
    return {name:comparison(y,p[i],p[j]) for name,i,j in [
        ("baseline_calibration",0,1),("native_real",1,2),("native_sham",1,3),("native_real_vs_sham",3,2),
        ("transfer_real",4,5),("transfer_sham",4,6),("transfer_real_vs_sham",6,5)]}


def decision(scopes):
    a=scopes["all"];real,sham=a["native_real"],a["native_sham"]
    accuracy=real["net"]>max(0,sham["net"])
    loss=real["after_log_loss"]<min(real["before_log_loss"],sham["after_log_loss"])
    transfer=a["transfer_real"]["net"]>max(0,a["transfer_sham"]["net"])
    return {"native_accuracy_beats_both":accuracy,"native_loss_beats_both":loss,"transfer_beats_both":transfer,
            "native_improved_over_baseline":real["net"]>0 or real["after_log_loss"]<real["before_log_loss"],
            "expand_original_two":accuracy or loss or transfer}


def main(tags):
    assert len(tags)==len(set(tags)) and all(t in {f"{p}{i}" for p in ("fold","alt") for i in range(5)} for t in tags)
    ids,y,m,known,late=load_members()
    x,truth,_,rawids=load_manifest()
    np.testing.assert_array_equal(rawids,ids); np.testing.assert_array_equal(truth,y)
    fees=x[FEES].to_numpy(float)
    masks={"all":np.ones(len(ids),bool),"later":late,"solo":x.BookingSize.to_numpy()==1,
           "multi":x.BookingSize.to_numpy()>1,"complete_zero":np.isfinite(fees).all(1)&(fees.sum(1)==0),
           "positive_bill":(fees>0).any(1)}
    permute_cell=2*(fees>0).any(1).astype(int)+(x.BookingSize.to_numpy()==1).astype(int)
    out={"protocol":sha256(PROTOCOL),"parents":MEMBERS,"weight":.25,"folds":{},"assignments":{}}
    for prefix in ("fold","alt"):
        batches=[]
        for tag in [t for t in tags if t.startswith(prefix)]:
            q,p,info=evaluate_fold(tag,ids,y,m.mean(0),permute_cell)
            info["scores"]=metrics(y[q],p);out["folds"][tag]=info;batches.append((q,p))
        if not batches:continue
        q=np.concatenate([v[0] for v in batches]); assert len(np.unique(q))==len(q)
        p=np.concatenate([v[1] for v in batches],axis=1)
        if len(batches)==5:np.testing.assert_array_equal(np.sort(q),np.flatnonzero(known) if prefix=="fold" else np.arange(len(y)))
        scores={}
        for name,mask in masks.items():
            sel=mask[q]
            if sel.any():scores[name]=metrics(y[q[sel]],p[:,sel])
        gate=decision(scores)
        if len(batches)==5:
            gate["passes_assignment_requirements"]=gate["transfer_beats_both"] and gate["native_improved_over_baseline"]
            if prefix=="fold":
                gate["historical_later_nonnegative"]=scores["later"]["transfer_real"]["net"]>=0
                gate["passes_assignment_requirements"] &= gate["historical_later_nonnegative"]
        out["assignments"][prefix]={"scores":scores,"gate":gate}
    if all(f"{p}{i}" in tags for p in ("fold","alt") for i in range(5)):
        gates=out["assignments"]
        out["eligible_for_export"]=all(s["gate"]["transfer_beats_both"] and s["gate"]["native_improved_over_baseline"]
                                       for s in gates.values()) and gates["fold"]["scores"]["later"]["transfer_real"]["net"]>=0
    dest=REPORT/("readout_"+"_".join(tags)+".json")
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for prefix,v in out["assignments"].items():
        print(prefix,v["gate"],{k:(a["fixed"],a["harmed"]) for k,a in v["scores"]["all"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags",nargs="+")
    with threadpool_limits(1):main(parser.parse_args().tags)
