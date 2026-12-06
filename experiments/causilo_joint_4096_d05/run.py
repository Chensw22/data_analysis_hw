"""Compare genuine 4096-row local in-context inference to member sampling from the same pool."""

from pathlib import Path
import sys
import json
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.independent_booking_partition_d05.assess import assess
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "causilo_joint_4096_d05"
REPORT = ROOT / "reports" / OUT.name
RELEASE = ART / "causilo_d02"
WEIGHT = "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
METHODS = ("long_context",)


def classify(plan, dest, capacity):
    import torch, resource
    from experiments.lightpfn_d02.run import load_manifest

    sys.path.insert(0, str(RELEASE / "packages"))
    from causilo import CausiloClassifier

    torch.set_num_threads(2)
    x, y, g, ids = load_manifest()
    with np.load(plan) as z:
        s, q = z["s"], z["q"]
    assert len(s) == 4096 and not np.isin(g[s], g[q]).any()
    model = CausiloClassifier(
        checkpoint_path=RELEASE / "model.safetensors",
        device="cpu",
        n_estimators=4,
        random_state=441,
        max_context=capacity,
        use_kv_cache=True,
    )
    model.fit(x.iloc[s], y[s])
    state = model._engine.state
    if capacity == 4096:
        assert not hasattr(state, "members") and len(state.dataset.ensemble.feature_signs) == 4
        counts = [len(state.dataset.targets)] * 4
    else:
        counts = [len(m.dataset.targets) for m in state.members]
    np.testing.assert_array_equal(counts, [capacity] * 4)
    prob = np.concatenate(
        [model.predict_proba(x.iloc[v])[:, 1] for v in np.array_split(q, (len(q) + 63) // 64)]
    )
    assert np.isfinite(prob).all()
    spot = np.sort(np.unique(np.linspace(0, len(q) - 1, min(11, len(q)), dtype=int)))
    check = model.predict_proba(x.iloc[q[spot]])[:, 1]
    np.testing.assert_allclose(check, prob[spot], atol=3e-5, rtol=3e-5)
    np.savez_compressed(
        dest,
        s=s,
        q=q,
        ids=ids[q],
        labels=y[s],
        p=prob,
        capacity=counts,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        batch_difference=np.max(abs(check - prob[spot])),
        weight=WEIGHT,
        protocol=sha256(REPORT / "protocol.json"),
    )


def layout(tag, ids, y, x):
    from experiments.causilo_cluster_context_d02.geometry import distances

    t, q = get_rows(tag)
    g = ids.astype("U4")
    assert not np.isin(g[t], g[q]).any()
    d, route = distances(x, t, q)
    pools = [t[np.argsort(v, kind="stable")[:4096]] for v in d.T]
    base = np.full(len(q), np.nan)
    for c, pool in enumerate(pools):
        selected = np.sort(pool[:2048])
        m = route == c
        if tag.startswith("alt"):
            src = ART / "independent_booking_partition_d05" / f"fold{tag[3:]}_context_reference.npz"
            with np.load(src) as z:
                np.testing.assert_array_equal(z["route"], route)
                np.testing.assert_array_equal(z["support"][c], selected)
                np.testing.assert_array_equal(z["ids"], ids[q])
                base[m] = z["causal"][m]
        else:
            src = ART / "causilo_four_member_context_d02" / f"{tag}_cluster{c}.npz"
            with np.load(src) as z:
                np.testing.assert_array_equal(z["train"], selected)
                np.testing.assert_array_equal(z["query"], q[m])
                base[m] = z["p"]
    assert np.isfinite(base).all()
    return t, q, route, np.sort(pools, axis=1), base


def arm(tag, c, pool, q, ids, y, cap):
    cache = OUT / f"{tag}_cluster{c}_{cap}.npz"
    legacy = ART / "causilo_wider_pool_d03" / f"{tag}_cluster{c}.npz"
    if cap == 2048 and legacy.exists():
        with np.load(legacy) as z:
            np.testing.assert_array_equal(z["train"], pool)
            np.testing.assert_array_equal(z["query"], q)
            if "device" in z and z["device"].item() == "cpu":
                return z["p"], sha256(legacy)
    if not cache.exists():
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            plan = Path(td) / "input.npz"
            tmp = Path(td) / "result.npz"
            np.savez_compressed(plan, s=pool, q=q)
            subprocess.run(
                [sys.executable, "-B", __file__, "worker", str(plan), str(tmp), str(cap)], check=True
            )
            tmp.replace(cache)
    with np.load(cache) as z:
        for k, v in (("s", pool), ("q", q), ("ids", ids[q]), ("labels", y[pool]), ("capacity", [cap] * 4)):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z["weight"].item() == WEIGHT
        return z["p"], sha256(cache)


def run(tag, x, ids, y):
    t, q, route, pools, base = layout(tag, ids, y, x)
    pred = np.full((2, len(q)), np.nan)
    sources = []
    for c, pool in enumerate(pools):
        m = route == c
        if not m.any():
            continue
        for a, cap in enumerate([4096, 2048]):
            pred[a, m], source = arm(tag, c, pool, q[m], ids, y, cap)
            sources.append(source)
        print(tag, c, int(m.sum()), flush=True)
    assert np.isfinite(pred).all()
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=pred,
        pools=pools,
        route=route,
        base=base,
        arm_hashes=sources,
        weight=WEIGHT,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(OUT / f"{tag}.npz")


def read(tag, ids, y, t, q):
    from experiments.lightpfn_d02.run import load_manifest

    x, _, _, roster = load_manifest()
    np.testing.assert_array_equal(roster, ids)
    a, b, r, s, base = layout(tag, ids, y, x)
    np.testing.assert_array_equal(t, a)
    np.testing.assert_array_equal(q, b)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("route", r),
            ("pools", s),
            ("base", base),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z["weight"].item() == WEIGHT
        p = z["p"]
        hashes = list(z["arm_hashes"])
    expected = []
    for c, pool in enumerate(s):
        m = r == c
        if not m.any():
            continue
        for j, cap in enumerate((4096, 2048)):
            prob, digest = arm(tag, c, pool, q[m], ids, y, cap)
            np.testing.assert_array_equal(prob, p[j, m])
            expected.append(digest)
    np.testing.assert_array_equal(expected, hashes)
    return base[None], p[None]


def pilot(ids, y, parent):
    results = {}
    labels = []
    old = []
    long = []
    for k in [4, 0]:
        tag = f"fold{k}"
        t, q = get_rows(tag)
        before, after = read(tag, ids, y, t, q)
        h = replay(parent[q], before[0], after[0, 0], 0.25, 1e-7)
        results[k] = comparison(y[q], parent[q], h)
        labels.extend(y[q])
        old.extend(before[0])
        long.extend(after[0, 0])
    native = comparison(np.array(labels), np.array(old), np.array(long))
    nets = [r["net"] for r in results.values()]
    stop = max(nets) <= 0 and sum(nets) <= -5 and native["net"] <= 0
    record = dict(protocol=sha256(REPORT / "protocol.json"), folds=results, native=native, stop=bool(stop))
    (REPORT / "pilot.json").write_text(json.dumps(record, indent=2) + "\n")
    print("pilot", nets, native["net"], stop, flush=True)
    return stop


if __name__ == "__main__":
    with threadpool_limits(2):
        if sys.argv[1] == "worker":
            classify(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        else:
            from experiments.lightpfn_d02.run import load_manifest

            ids, y, parent, *_ = load_booking_conformity()
            x, labels, _, known = load_manifest()
            np.testing.assert_array_equal(labels, y)
            np.testing.assert_array_equal(known, ids)
            assert sha256(RELEASE / "model.safetensors") == WEIGHT
            OUT.mkdir(exist_ok=True)
            for tag in sys.argv[1:]:
                if tag == "pilot":
                    if pilot(ids, y, parent):
                        break
                elif tag == "report":
                    r = assess(OUT, REPORT, read, METHODS, "rank_first_causilo_joint_4096")
                    if not r["repeat"]:
                        break
                else:
                    run(tag, x, ids, y)
