"""Compare forward and reverse native TabICL conditionals given the same labeled witnesses."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_row_representation_d03.run import estimator
from experiments.xrfm_d02.evaluate import encode
from scored_context_incumbent import ART, load_crossed_region

NAME = "tabicl_reverse_witness_d04"
OUT = ART / NAME
REPORT = ROOT / "reports" / NAME
N_ANCHORS, N_WITNESSES = 128, 16
EPS = 1e-6


def distinct_bookings(candidates, group, count):
    _, first = np.unique(group[candidates], return_index=True)
    selected = candidates[np.sort(first)[:count]]
    assert len(selected) == count
    return selected


def native(frame, train, labels, ask, check=False):
    model = estimator(1, False)
    model.fit(frame.iloc[train], labels)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    p = model.predict_proba(frame.iloc[ask])[:, 1].astype(float)
    if check:
        reverse = model.predict_proba(frame.iloc[ask[::-1]])[:, 1]
        np.testing.assert_allclose(p, reverse[::-1], atol=2e-5, rtol=0)
    return p.clip(EPS, 1-EPS)


def predict(tag, champion):
    x, y, ids, support, q = read_rows(tag)
    group = np.array([i[:4] for i in ids])
    eligible = q[np.abs(champion[q]-.5) <= .05]
    assert not np.isin(group[q], group[support]).any()
    geometry, _ = encode(x, support)
    rng = np.random.default_rng(441)
    anchors = distinct_bookings(rng.permutation(support), group, N_ANCHORS)
    pool = support[~np.isin(group[support], group[anchors])]
    p_prior = native(x, anchors, y[anchors], eligible)
    cases = []
    started = time.perf_counter()
    for i, row in enumerate(eligible):
        filename = OUT/f"{tag}_{ids[row]}.npz"
        dist = np.sum((geometry[pool]-geometry[row])**2, axis=1)
        witnesses = distinct_bookings(pool[np.argsort(dist, kind="stable")], group, N_WITNESSES)
        permuted = np.random.default_rng(441+row).permutation(y[witnesses])
        if not filename.exists():
            forward = []
            for target in (y[witnesses], permuted):
                forward.append(native(x, np.r_[anchors,witnesses], np.r_[y[anchors],target], [row])[0])
            # The candidate label exists only within this hypothetical fit. The held
            # passenger's real outcome is never accessed during inference.
            conditioned = np.stack([native(x, np.r_[anchors,row], np.r_[y[anchors],label],
                                            witnesses, check=i==0) for label in (0,1)])
            tmp = filename.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, anchors=ids[anchors], witnesses=ids[witnesses], truth=y[witnesses],
                                placebo=permuted, forward=forward, conditioned=conditioned)
            tmp.replace(filename)
        with np.load(filename) as saved:
            for key, expected in (("anchors",ids[anchors]),("witnesses",ids[witnesses]),
                                  ("truth",y[witnesses]),("placebo",permuted)):
                np.testing.assert_array_equal(saved[key], expected)
            conditional = saved["conditioned"]
            normal = saved["forward"]
        scores = []
        for j, target in enumerate((y[witnesses], permuted)):
            likelihood = np.where(target[None,:] == 1, conditional, 1-conditional)
            log_bf = (np.log(likelihood[1])-np.log(likelihood[0])).sum()/np.sqrt(N_WITNESSES)
            scores.append(expit(logit(p_prior[i])+log_bf))
        cases.append([*normal, *scores])
    arr = np.asarray(cases)
    ix = np.searchsorted(q,eligible)
    np.testing.assert_array_equal(q[ix], eligible)
    all_arms = np.full((len(q),4), .5)
    all_arms[ix] = arr
    candidate = replay(champion[q,None],all_arms[:,:2],all_arms[:,2:],.5,1e-7)
    np.savez_compressed(OUT/f"{tag}_aggregate.npz", ids=ids[q], q=q, eligible=eligible,
                        voter_ids=ids[support], prior=p_prior, arms=all_arms, p=candidate)
    print(tag, len(eligible), round(time.perf_counter()-started, 2), flush=True)
    return q, eligible, all_arms, candidate


def main():
    import torch
    torch.set_num_threads(1)
    ids, y, champion, known, late = load_crossed_region()
    n = len(y)
    results = np.full((n, 2), np.nan)
    probes = np.full((n, 2), np.nan)
    report = dict(reference=59326492, design="Use the 0.45 to 0.55 band of the frozen parent. Fix 128 distinct anchor bookings from its ordinary training context. Select 16 distinct nearest witness bookings outside the anchors using standardized original numerical fields and one-hot categories. Use one native TabICL member with seed 441. Compare direct conditioning on all 16 witness labels against a reverse update: append the query with each hypothetical binary outcome to the 128 anchors, predict each witness, sum its observed-label log likelihood ratio, and divide by sqrt(16) for correlated witness evidence. Transfer half the reverse-minus-forward log odds to the parent. The placebo permutes labels among the same witnesses and recomputes both directions.",
                  gate="Continue if the primary transfer improves on the champion and on identically computed permuted-witness transfer in the first two folds combined. Require the same gains in five folds before test export.", folds={})
    for k in (4, 0, 1, 2, 3, "full"):
        q, eligible, arms, p = predict(k, champion)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_vs_59326492"] = int(((p[:,0]>=.5)!=(champion[q]>=.5)).sum())
            freeze(ids[q],champion[q],arms[:,0],arms[:,2],p[:,0],report,version="rank_first_native_reverse_witness")
            return
        results[q] = p
        probes[eligible] = arms[np.searchsorted(q,eligible)][:,[0,2]]
        obs = np.isfinite(results[:,0])
        seen = np.isfinite(probes[:,0])
        report["folds"][k] = dict(eligible=len(eligible), delta=comparison(y[q],champion[q],p[:,0]))
        report["all"] = comparison(y[obs],champion[:n][obs],results[obs,0])
        report["against_permuted"] = comparison(y[obs],results[obs,1],results[obs,0])
        report["native"] = comparison(y[seen],probes[seen,0],probes[seen,1])
        report["later"] = comparison(y[late],champion[:n][late],results[late,0])
        if k==3:
            np.testing.assert_array_equal(obs,known)
        stop = k in (0,3) and min(report[s]["net"] for s in ("all","against_permuted"))<=0
        report["status"] = "retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report, indent=2)+"\n")
        if stop:
            return


if __name__ == "__main__":
    for folder in (REPORT, OUT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
