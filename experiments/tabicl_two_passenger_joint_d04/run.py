"""Estimate all four outcomes of a two-person booking from both passenger records."""
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

NAME = "tabicl_two_passenger_joint_d04"
OUT = ART / NAME
REPORT = ROOT / "reports" / NAME
VERSION = "rank_first_tabicl_two_person_joint_table"


def fit(tag):
    import pandas as pd
    import torch
    from experiments.tababax_probe_d03.run import read_rows
    from experiments.tabicl_row_representation_d03.run import estimator
    torch.set_num_threads(1)
    k = "full" if tag == "full" else int(tag)
    x, y, ids, _, q = read_rows(k)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        group = z["group"]
        np.testing.assert_array_equal(ids, z["ids"])
        train = np.arange(len(y)) if k == "full" else np.flatnonzero(
            ~z["reserved"][:len(y)] & (z["folds"][0, :len(y)] != k))
    members = np.flatnonzero(np.bincount(group)[group] == 2)
    grouped = members[np.argsort(group[members], kind="stable")].reshape(-1, 2)
    np.testing.assert_array_equal(group[grouped[:,0]], group[grouped[:,1]])
    partner = np.full(len(ids), -1)
    partner[grouped.ravel()] = grouped[:, ::-1].ravel()
    support = np.sort(grouped[np.isin(grouped, train).all(axis=1)].ravel())
    paired_q = q[partner[q] >= 0]
    ask = np.unique(np.r_[paired_q, partner[paired_q]])
    assert len(support) and not np.isin(group[support], group[ask]).any()
    descriptor = x.drop(columns="BookingSize")
    person_a = descriptor.iloc[members].reset_index(drop=True).add_prefix("First_")
    person_b = descriptor.iloc[partner[members]].reset_index(drop=True).add_prefix("Second_")
    table = pd.concat([person_a, person_b], axis=1)
    s, t = np.searchsorted(members, support), np.searchsorted(members, ask)
    np.testing.assert_array_equal(members[s], support)
    np.testing.assert_array_equal(members[t], ask)
    out = {}
    labels = dict(first=y[support], second=y[partner[support]],
                  joint=2*y[support] + y[partner[support]])
    for name, label in labels.items():
        model = estimator(4, False)
        model.fit(table.iloc[s], label)
        np.testing.assert_array_equal(model.classes_, np.arange(4 if name=="joint" else 2))
        pred = []
        for first in range(0, len(t), 192):
            pred.append(model.predict_proba(table.iloc[t[first:first+192]]))
        out[name] = np.concatenate(pred, axis=0).astype(float)
        del model
        gc.collect()
    first = np.searchsorted(ask, paired_q)
    second = np.searchsorted(ask, partner[paired_q])
    joint = out["joint"].reshape(-1, 2, 2)
    np.testing.assert_allclose(joint.sum((1, 2)), 1, atol=1e-5)
    coherent = (joint[first] + joint[second].transpose(0, 2, 1)) / 2
    positive = coherent[:, 1, :].sum(axis=1)
    independent = (out["first"][first, 1] + out["second"][second, 1]) / 2
    path = OUT/f"{tag}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, q=q, paired_q=paired_q, ids=ids[paired_q], support=ids[support],
                        ask=ids[ask], coherent=coherent, probability=positive, control=independent,
                        first_only=out["first"][first, 1], joint_one_orientation=joint[first, 1, :].sum(1), **out)
    temp.replace(path)


def main():
    ids, y, champion, known, later = load_crossed_region()
    n = len(y)
    oof = np.full(n, np.nan)
    native = np.full((n, 2), np.nan)
    report = dict(reference=59326492, folds={}, method="Use complete two-person bookings only. Both orders of the two raw passenger records appear in each training context. A single four-outcome classifier gives the joint outcome table. Average the original table with the transposed reverse-order table. The matched baseline fits two binary classifiers on the same features and contexts and averages the focal marginal from the corresponding two orders. Apply half the resulting log-odds difference to 59326492 on two-person bookings.", gate="Pool late 4 and early 0. If neither direct joint modeling nor its fixed transfer helps at pilot, stop. Require both five-fold gains to export.")
    for k in (4, 0, 1, 2, 3, "full"):
        tag = str(k)
        cache = OUT/f"{tag}.npz"
        if not cache.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"), "-Bu", __file__, tag], check=True)
        with np.load(cache) as z:
            q, paired_q = z["q"], z["paired_q"]
            np.testing.assert_array_equal(ids[paired_q], z["ids"])
            pos = np.searchsorted(q, paired_q)
            np.testing.assert_array_equal(q[pos], paired_q)
            before, after = np.full(len(q), .5), np.full(len(q), .5)
            before[pos], after[pos] = z["control"], z["probability"]
            training_bookings = len(z["support"])//2
        scores = replay(champion[q], before, after, .5, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_vs_59326492"] = int(np.sum((scores>=.5)!=(champion[q]>=.5)))
            freeze(ids[q], champion[q], before, after, scores, report, version=VERSION)
            return
        oof[q] = scores
        native[paired_q] = np.column_stack([before[pos], after[pos]])
        seen = np.isfinite(oof)
        pair = np.isfinite(native[:,0])
        report["folds"][k] = dict(training_bookings=training_bookings, pair_passengers=len(paired_q),
                                  native=comparison(y[paired_q], before[pos], after[pos]),
                                  transferred=comparison(y[q], champion[q], scores))
        report["native"] = comparison(y[pair], native[pair,0], native[pair,1])
        report["all"] = comparison(y[seen], champion[:n][seen], oof[seen])
        report["later"] = comparison(y[later], champion[:n][later], oof[later])
        gains = [report[key]["net"] for key in ("native","all")]
        stop = (k==0 and max(gains)<=0) or (k==3 and min(gains)<=0)
        if k == 3:
            np.testing.assert_array_equal(seen, known)
        report["status"] = "retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(k, gains, report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for folder in (OUT, REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv)==2:
            fit(sys.argv[1])
        else:
            main()
