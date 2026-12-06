"""Separate changes in per-member context capacity from changes in neighborhood sampling."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_joint_4096_d05 import run as joint
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

REPORT = ROOT / "reports/causilo_capacity_interval_d06"


def forecasts(tag, ids, y):
    t, q = get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    with np.load(joint.OUT / f"{tag}.npz") as z:
        for key, value in (("q", q), ("t", t), ("ids", ids[q]), ("labels", y[t]),
                           ("weight", joint.WEIGHT), ("protocol", sha256(joint.REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[key], value)
        short, route, pools, two, hashes = (z[k] for k in ("base", "route", "pools", "p", "arm_hashes"))
    assert np.isin(pools, t).all() and set(np.unique(route)) <= set(range(len(pools)))
    inputs = []
    for region in np.unique(route):
        rows = route == region
        origin = joint.ART / "causilo_four_member_context_d02" / f"{tag}_cluster{region}.npz"
        with np.load(origin) as original:
            np.testing.assert_array_equal(original["query"], q[rows])
            np.testing.assert_array_equal(original["p"], short[rows])
            assert np.isin(original["train"], pools[region]).all()
        for arm, capacity in enumerate((4096, 2048)):
            archived, digest = joint.arm(tag, region, pools[region], q[rows], ids, y, capacity)
            np.testing.assert_array_equal(archived, two[arm, rows])
            inputs.append(digest)
    np.testing.assert_array_equal(inputs, hashes)
    long, sampled = two
    projected = np.clip(long, np.minimum(short, sampled), np.maximum(short, sampled))
    delta = odds(long) - odds(projected)
    between = (short - long) * (sampled - long) <= 0
    np.testing.assert_array_equal(delta[between], 0)
    perm = np.arange(len(q))
    rng = np.random.default_rng(643001)
    for region in np.unique(route):
        rows = np.flatnonzero(route == region)
        ranked = rows[np.argsort(short[rows], kind="stable")]
        for cell in np.array_split(ranked, (len(rows) + 31) // 32):
            perm[cell] = rng.permutation(cell)
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(q)))
    return q, projected, long, sampled, short, delta[perm]


def main():
    ids, y, members, known, late = load_members()
    center = members.mean(0)
    q0 = np.flatnonzero(known)
    references = dict(zip(MEMBERS, members, strict=True), mean=center)
    stacks = np.full((5, len(y)), np.nan)
    result = dict(protocol=sha256(REPORT / "protocol.json"), inputs={}, folds={})
    for i in range(5):
        tag = f"fold{i}"
        q, projected, long, sampled, short, sham = forecasts(tag, ids, y)
        stacks[:, q] = [projected, long, sampled, short, sham]
        p = replay(center[q], projected, long, .25, 1e-7)
        result["folds"][tag] = comparison(y[q], center[q], p)
        result["inputs"][tag] = sha256(joint.OUT / (tag + ".npz"))
    np.testing.assert_array_equal(np.isfinite(stacks), np.broadcast_to(known, stacks.shape))
    for scope, q in (("overall", q0), ("later", np.flatnonzero(late))):
        projected, long, sampled, short, sham = stacks[:, q]
        native = replay(short, projected, long, 1., 1e-7)
        transfer = {}
        for name, ref in references.items():
            p = replay(ref[q], projected, long, .25, 1e-7)
            s = expit(odds(ref[q]) + .25 * sham)
            transfer[name] = dict(real=comparison(y[q], ref[q], p), shuffled=comparison(y[q], ref[q], s))
        direct = {name: comparison(y[q], center[q], (4 * center[q] + arr) / 5)
                  for name, arr in (("long", long), ("sampled", sampled), ("short", short))}
        result[scope] = dict(native=comparison(y[q], short, native), outside=int((long != projected).sum()),
                             transfer=transfer, absolute_mixture=direct)
    means = result["overall"]["transfer"]["mean"]
    native = result["overall"]["native"]
    result["full_fit"] = (means["real"]["net"] > max(0, means["shuffled"]["net"])
                          and result["later"]["transfer"]["mean"]["real"]["net"] >= 0
                          and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    if result["full_fit"] and (joint.OUT / "full.npz").exists():
        q, projected, long, *_ = forecasts("full", ids, y)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        p = replay(center[q], projected, long, .25, 1e-7)
        freeze(ids[q], center[q], projected, long, p, result, version="rank_first_capacity_interval", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v["net"] for k, v in means.items()}, result["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
