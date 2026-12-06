"""Fit triple-positive purchase contrasts and compare frozen references on two booking splits."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.booking_graph_variation_d05.run import read as graph
from experiments.causilo_joint_4096_d05.capacity_interval import forecasts as capacity
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_index_directions_d05.run import get_rows, roster
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.three_service_joint_amounts_d06.fiber import check, predict, SAMPLES
from kaggle_workflow import sha256, validate_submission

OUT = ROOT / "artifacts/three_service_joint_amounts_d06"
REPORT = ROOT / "reports" / OUT.name


def revise(parent, offset):
    return np.where(offset == 0, parent, expit(logit(np.clip(parent, 1e-7, 1-1e-7)) + .25 * offset))


def fold(tag, ids, y, members, amounts, homes):
    t, q = get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    seed = 908140 + (11 if tag.startswith("alt") else 0) + (5 if tag == "full" else int(tag[-1]))
    lower, delta, active, flexible = predict(amounts, homes, y[t], t, q, seed)
    ref = references(tag, ids, y, members.mean(0))
    primary = ref.get("scored", ref.get("four_model"))
    if tag.startswith("fold"):
        old, new = graph(tag, ids, y, t, q)
        ref["59421538"] = replay(members[0, q], old[0], new[0, 0], .25, 1e-7)
        ix, old, new, *_ = capacity(tag, ids, y)
        np.testing.assert_array_equal(ix, q)
        ref["59426455"] = replay(primary, old, new, .25, 1e-7)
    path = OUT / f"{tag}.npz"
    np.savez_compressed(path, t=t, q=q, ids=ids[q], train_y=y[t], active=active, lower=lower,
                        delta=delta, ref=primary, seed=seed, flexible=flexible, protocol=sha256(REPORT/"protocol.json"))
    return q, primary, lower, delta, active, flexible, ref


def evaluate(prefix, data, known, late):
    ids, y, *_ = data
    n = len(y)
    lower, base = np.full((2,n), np.nan)
    delta = np.full((1+SAMPLES,n), np.nan)
    active, foldnum = np.zeros(n,int), np.full(n,-1)
    other, archive = {}, {}
    for k in range(5):
        tag = f"{prefix}{k}"
        q, p, a, d, b, flex, refs = fold(tag, *data)
        assert (foldnum[q] == -1).all()
        base[q], lower[q], delta[:,q], active[q], foldnum[q] = p,a,d,b,k
        archive[tag] = dict(sha256=sha256(OUT/f"{tag}.npz"), flexible_home_triples=flex)
        for name in ("59421538", "59426455"):
            if name in refs:
                other.setdefault(name,np.full(n,np.nan))[q] = refs[name]
    have = foldnum >= 0
    np.testing.assert_array_equal(have, known if prefix == "fold" else np.ones_like(known))
    moved = revise(base, delta)
    results = {}
    for name, m in {"overall":have, "exposed":have & (active > 0), "historical_later":late,
                    "fold4":foldnum==4, "common":known}.items():
        count = ((moved[1:,m] >= .5) == y[m]).sum(1) - ((base[m] >= .5) == y[m]).sum()
        sub = m & (active > 0)
        results[name] = dict(transfer=comparison(y[m],base[m],moved[0,m]),
                             control_net_mean=float(np.mean(count)), control_net_range=[int(count.min()),int(count.max())],
                             control_net_90pct=float(np.quantile(count,.9)), control_net=count.tolist(),
                             native_exposed=comparison(y[sub],expit(lower[sub]),expit(lower[sub]+delta[0,sub])))
    return dict(scores=results, packets=archive, other_scored_references={
        name:comparison(y[have],p[have],revise(p[have],delta[0,have])) for name,p in other.items()})


def main():
    check()
    ids, y, members, known, late = load_members()
    charges, homes, _ = roster(ids)
    data = ids, y, members, charges, homes
    hist, alt = [evaluate(p, data, known, late) for p in ("fold", "alt")]
    def progress(r):
        m = r["scores"]["overall"]
        return (m["transfer"]["net"] > max(0,m["control_net_mean"]) and
                m["native_exposed"]["after_log_loss"] < m["native_exposed"]["before_log_loss"])
    ok = progress(hist) and progress(alt) and hist["scores"]["historical_later"]["transfer"]["net"] >= 0
    out = dict(protocol=sha256(REPORT/"protocol.json"),historical=hist, repartitioned=alt, eligible=ok)
    if ok:
        q,p,a,d,active,_,_ = fold("full", *data)
        np.testing.assert_array_equal(ids[q],ids[len(y):])
        prediction = revise(p,d[0])
        with np.load(OUT/"full.npz") as z:
            np.testing.assert_array_equal(prediction,revise(z["ref"],z["delta"][0]))
        decisions = pd.Series(prediction>=.5,index=ids[q])
        seen = []
        for path in (ROOT/"reports").glob("*/online_attempts/*.json"):
            receipt = json.loads(path.read_text())
            old = ROOT/"artifacts"/receipt["run"]/"submission.csv"
            assert sha256(old) == receipt["file_sha256"]
            series = pd.read_csv(old).set_index("PassengerId").Transported
            if np.array_equal(series.loc[decisions.index], decisions):
                seen.append(receipt["submission_ref"])
        out["duplicates"] = seen
        if not seen:
            csv = OUT/"submission.csv"
            decisions.rename("Transported").rename_axis("PassengerId").to_csv(csv)
            out["export"] = validate_submission(csv,ROOT/"data/official/test.csv")
            out["packet_sha256"] = sha256(OUT/"full.npz")
    (REPORT/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    for r in (hist,alt):
        s=r["scores"]["overall"]
        print(s["transfer"],s["control_net_mean"],s["native_exposed"],flush=True)
    print(ok,flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
