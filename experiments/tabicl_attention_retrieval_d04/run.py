"""Evaluate fixed Hellinger-attention retrieval against the scored native row-context classifier."""
import json
import os
from pathlib import Path
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, representation_contexts

STUDY = "tabicl_attention_retrieval_d04"
OUT, REPORT = ART / STUDY, ROOT / "reports" / STUDY
OLD = ART / "tabicl_row_representation_d03"
PAIR = "proposal_rank_first_eight_region_plus_tabicl_representation"
VERSION = "rank_first_tabicl_row_and_attention_regions"


def execute(tag, mode):
    subprocess.run([str(ROOT/".venv-tabpfn/bin/python"), "-Bu", str(Path(__file__).with_name("worker.py")),
                    tag, str(mode)],check=True)


def forecast(tag, ids, query, eight, ordinary, scored_regional, incumbent, weight, clip):
    plan = OUT / f"{tag}_geometry.npz"
    if not plan.exists():
        execute(tag, "geometry")
    with np.load(plan) as g, np.load(OLD / f"{tag}_geometry.npz") as old:
        np.testing.assert_array_equal(query, g["query"])
        np.testing.assert_array_equal(ids[query], g["ids"])
        np.testing.assert_array_equal(old["query"], query)
        np.testing.assert_array_equal(g["train"], old["train"])
        np.testing.assert_array_equal(g["anchor"], old["anchor"])
        route, support = g["route"], g["support"]
        old_route, old_support = old["assign"], old["support"]
        pool = g["train"]
        details = dict(anchor_bin_sizes=g["bin_sizes"].tolist(), train_centers=g["cluster_sizes"].tolist(),
                       query_centers=np.bincount(route,minlength=6).tolist(),
                       same_booking_filtered_training_rows=int(g["same_order_masked_train_rows"]),
                       reused_ordinary_query_projections=bool(g["reused_projections"]),
                       ordinary_probability_replay_error=float(g["ordinary_replay_error"]),
                       signature_replay_error=float(g["signature_replay_error"]))
    signature = sha256(plan)
    p, original = np.full(len(query),np.nan), np.full(len(query),np.nan)
    overlap = np.array([[len(np.intersect1d(s,t)) for t in old_support] for s in support])
    details["mean_retrieved_rows_shared_with_scored_context"] = float(overlap[route,old_route].mean())
    for c in range(6):
        path = OUT/f"{tag}_cluster{c}.npz"
        if not path.exists():
            execute(tag, c)
        mask = route == c
        with np.load(path) as fit:
            np.testing.assert_array_equal(fit["ids"],ids[query[mask]])
            np.testing.assert_array_equal(fit["support"],support[c])
            np.testing.assert_array_equal(fit["support_ids"],ids[support[c]])
            assert str(fit["geometry_sha256"]) == signature
            assert np.isin(support[c],pool).all()
            p[mask] = fit["p"]
        with np.load(OLD/f"{tag}_cluster{c}.npz") as prev:
            mask_old=old_route==c
            np.testing.assert_array_equal(prev["query"],query[mask_old])
            np.testing.assert_array_equal(prev["support"],old_support[c])
            original[mask_old] = prev["p"]
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(scored_regional, original)
    np.testing.assert_array_equal(incumbent[query], replay(eight[query],ordinary,original,weight,clip))
    mixture = .5*(original+p)
    values=dict(parent=incumbent[query],mix=replay(eight[query],ordinary,mixture,weight,clip),
                attention_only=replay(eight[query],ordinary,p,weight,clip),native_mean=mixture,
                native_attention=p,native_previous=original)
    np.savez_compressed(OUT/f"{tag}_aligned.npz", q=query, ids=ids[query], ordinary=ordinary,
                        underlying=eight[query], **values)
    return values,details


def paired(truth, v):
    return {name:comparison(truth,v[a],v[b]) for name,a,b in (
        ("mixture_vs_59326492","parent","mix"),("attention_vs_59326492","parent","attention_only"),
        ("native_mixture_vs_row","native_previous","native_mean"),
        ("native_attention_vs_row","native_previous","native_attention"))}


def main():
    ids,y,incumbent,known,late=load_crossed_region()
    rid,truth,eight,mask,later=load_eight_region()
    for a,b in zip((rid,truth,mask,later),(ids,y,known,late)):
        np.testing.assert_array_equal(a,b)
    n=len(y)
    contexts=list(representation_contexts(ids,n,known))
    with np.load(ART/PAIR/"prediction_packet.npz") as packet:
        clip,weight=packet["clip"].item(),packet["weight"].item()
    assert weight==.5
    report=dict(reference=59326492, status="running", folds={}, method=
        "Assign the frozen 2,048 ordinary anchors to 32 nonempty KMeans bins from their 15 original "
        "fields alone (log1p spending, median-fill and z-score numeric fields, missingness and one-hot "
        "categoricals). Every passenger enters the four-view model as a query. At its final ICL layer, "
        "exclude all same-booking anchor keys prior to each head softmax, then average eight heads and "
        "four views into 32 probabilities. Take the elementwise square root and cluster eligible "
        "training signatures into six centers. Retrieve 2,048 nearest eligible passengers per center "
        "and fit an original native four-view expert on each. Average its probabilities equally with "
        "the scored native row expert before the unchanged 0.5 regional-minus-ordinary odds increment.",
        scope="All training and held signatures use query-only inputs. The ordinary encoder is supervised by "
              "the fixed training anchor and contextualizes it in earlier layers. Same-order exclusion applies "
              "to direct attention mass in the final layer; other keys retain their native contextual information.",
        gate="Proceed past folds 4 and 0 only if the pooled primary accuracy improves. Require positive "
             "five-fold primary accuracy versus 59326492 before fitting or freezing test predictions.")
    archive={}
    for k in (4,0,1,2,3,"full"):
        tag = "full" if k=="full" else f"fold{k}"
        q,ordinary,old=contexts[-1 if k=="full" else k]
        v,details=forecast(tag,ids,q,eight,ordinary,old,incumbent,weight,clip)
        if k=="full":
            np.testing.assert_array_equal(q,np.arange(n,len(ids)))
            report["full"]=dict(changed_vs_59326492=int(((incumbent[q]>=.5)!=(v["mix"]>=.5)).sum()),**details)
            report["status"]="frozen"
            freeze(ids[q],eight[q],ordinary,v["native_mean"],v["mix"],report,version=VERSION,weight=weight,clip=clip)
        else:
            for key,p in v.items():
                if key not in archive:
                    archive[key]=np.full(n,np.nan)
                archive[key][q]=p
            used=np.isfinite(archive["mix"])
            result=paired(y[q],v)
            report["folds"][tag]=dict(**result,**details)
            for label,mask in (("combined",used),("later",used&late)):
                report[label]=paired(y[mask],{key:p[mask] for key,p in archive.items()})
            if k==3:
                np.testing.assert_array_equal(used,known)
            if k in (0,3) and report["combined"]["mixture_vs_59326492"]["net"]<=0:
                report["status"]="retired_pilot" if k==0 else "retired_five_folds"
            print(tag,{key:val["net"] for key,val in result.items()},report["status"],flush=True)
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["status"].startswith("retired"):
            return


if __name__=="__main__":
    with threadpool_limits(1):
        main()
