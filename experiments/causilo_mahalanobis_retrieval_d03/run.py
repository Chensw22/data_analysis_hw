"""Compare two local distances with identical routing, context capacity and Causilo members."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_four_member_context_d02 import run as original
from experiments.causilo_four_member_context_d02.subcenters import coordinates
from experiments.causilo_four_member_context_d02.wider_pool import combine, export
from scored_context_incumbent import load_four_member

NAME = "causilo_mahalanobis_retrieval_d03"
ART = ROOT / "artifacts" / NAME
REPORT = ROOT / "reports" / NAME


def infer(x, groups, train, query, prefix):
    assert not np.intersect1d(groups[train], groups[query]).size
    coords = coordinates(x, train)
    model = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(coords[train])
    baseline_distance = model.transform(coords[train])
    routing = model.predict(coords[query])
    p = np.full(len(query), np.nan)
    coverage = []
    for c, center in enumerate(model.cluster_centers_):
        pos = np.flatnonzero(routing == c)
        members = model.labels_ == c
        local = np.cov(coords[train][members], rowvar=False)
        # Equal shrinkage toward the original Euclidean geometry also stabilizes the one-hot null space.
        factor = cholesky(.5 * (local + np.eye(len(center))), lower=True)
        whitened = solve_triangular(factor, (coords[train] - center).T, lower=True)
        distance = np.einsum("ij,ij->j", whitened, whitened)
        selected = np.sort(train[np.argsort(distance, kind="stable")[:original.LIMIT]])
        with np.load(original.OUT / f"{prefix}_cluster{c}.npz") as old:
            old_support = old["train"]
            np.testing.assert_array_equal(old["query"], query[pos])
            np.testing.assert_array_equal(old_support, np.sort(train[np.argsort(baseline_distance[:,c],kind="stable")[:original.LIMIT]]))
        p[pos] = original.predict(selected, query[pos], ART / f"{prefix}_cluster{c}.npz")
        coverage.append(dict(cluster=c, queries=len(pos), members=int(members.sum()),
                             common_support=len(np.intersect1d(old_support, selected))))
    assert np.isfinite(p).all()
    return p, coverage


def run():
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, parent, known, late = load_four_member()
    x, truth, group, roster = original.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, truth)
    n = len(y)
    with np.load(original.BANK/"design.npz") as z, np.load(original.OUT/"aligned.npz") as cached:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(cached["ids"],ids[:n])
        np.testing.assert_array_equal(cached["known"],known)
        folds, reserve = z["folds"][0,:n], z["reserved"][:n]
        old = cached["cluster4"]
    new = np.full(n,np.nan)
    updated = np.full(n,np.nan)
    report=dict(reference=59260190, seed=441, support_size=2048, members=4,
               rule="Keep six original query regions and centers. Rank training passengers by squared Mahalanobis distance with covariance (within-region covariance + identity)/2. Half logit substitution of the conditional score.",
               criterion="Continue if the later and early-0 pilots have positive total gain and the later fold does not lose. Export only with positive overall gain and nonnegative later gain.",
               folds={}, status="running")
    for k in (4,0,1,2,3):
        train=np.flatnonzero(~reserve & (folds!=k))
        query=np.flatnonzero(known & (folds==k))
        if k==4:
            np.testing.assert_array_equal(query,np.flatnonzero(late))
        raw, evidence=infer(x,group,train,query,f"fold{k}")
        new[query]=raw
        updated[query]=combine(parent[query],raw,old[query])
        use=known & (folds==k)
        report["folds"][str(k)]=dict(transfer=original.metrics(y,parent[:n],updated,use),
                                     direct=original.metrics(y,old,new,use),coverage=evidence)
        tested=known & np.isfinite(updated)
        report["overall"]=original.metrics(y,parent[:n],updated,tested)
        report["direct_overall"]=original.metrics(y,old,new,tested)
        print(k,report["folds"][str(k)]["transfer"],report["folds"][str(k)]["direct"],flush=True)
        if k==0 and (report["overall"]["net"]<=0 or report["folds"]["4"]["transfer"]["net"]<0):
            report["status"]="stopped_after_pilot"
        if k==3:
            assert np.array_equal(tested,known)
            report["status"]="eligible" if report["overall"]["net"]>0 and report["folds"]["4"]["transfer"]["net"]>=0 else "no_release"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["status"]=="stopped_after_pilot":
            return
    if report["status"]=="eligible":
        train=np.arange(n)
        query=np.arange(n,len(ids))
        score, coverage=infer(x,group,train,query,"full")
        with np.load(ART.parent/"proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids[n:])
            old_test=z["cluster4"]
        if np.any((combine(parent[n:],score,old_test)>=.5)!=(parent[n:]>=.5)):
            report["frozen"]=export(ids[n:],train,parent[n:],score,old_test,
                    dict(reference=59260190,validation=report["overall"],folds=report["folds"],test_contexts=coverage,
                         rule=report["rule"]),version="rank_first_mahalanobis_retrieval")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(2):
        run()
