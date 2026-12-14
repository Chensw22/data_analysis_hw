"""Check whether two unadjusted trees support changes by the masked local model."""

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from catboost import CatBoostClassifier
from exaone_validation_data import compact_features, CATEGORICAL
from spend_simplex_likelihood_n23 import design
from online_iteration_d11 import replay
from experiments.local_d14 import booking3, booking3_eval, submit_replay
from experiments.local_d14.roster_contrasts import ART, CACHE, ROOT, REPORT, sha256, odds, paired

PRIOR = ART / "proposal_d13_neighborhood"
BASES = ("ranked", "payer_age", "blend")
SEED = submit_replay.SEED


def matrices(ids):
    frame = pd.concat(
        [
            pd.read_csv(
                ROOT / "data/official" / f"{name}.csv", usecols=lambda k: k not in ("Name", "Transported")
            )
            for name in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    raw = compact_features(frame)
    return raw, design(raw)[0]


def trees(features, g, t, labels, q, seed_offset=0):
    assert labels.shape == t.shape and not np.intersect1d(g[t], g[q]).size
    # Match the compact and budget controls with a single CPU thread.
    pred = []
    for frame, (steps, rate, l2, seed) in zip(
        features, [(350, 0.065, 3, 1923), (480, 0.045, 6, 345)], strict=True
    ):
        model = CatBoostClassifier(
            iterations=steps,
            depth=6,
            learning_rate=rate,
            l2_leaf_reg=l2,
            random_seed=seed + seed_offset,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(frame.iloc[t], labels, cat_features=CATEGORICAL)
        pred.append(model.predict_proba(frame.iloc[q], thread_count=1)[:, 1])
    return np.stack(pred)


def proposals(parent, local, tree):
    """Compare confidence within each query set, without using any outcomes."""
    p = np.vstack([parent, local, tree])
    assert p.shape == (4, len(parent)) and np.isfinite(p).all()
    margin = np.abs(p - 0.5)
    rank = rankdata(margin, axis=1, method="average")
    differ = (p >= 0.5) != (parent >= 0.5)
    support = differ & (rank > rank[0])
    return dict(
        consensus=np.where(support[1:].all(0), local, parent),
        no_rank=np.where(differ[1:].all(0), local, parent),
        absolute=np.where((differ[1:] & (margin[1:] > margin[0])).all(0), local, parent),
        trees=np.where(support[2:].all(0), tree.mean(0), parent),
        local=np.where(support[1], local, parent),
    )


def transfer(base, suggested, external):
    selected = ((base >= 0.5) != (suggested >= 0.5)) & ((base >= 0.5) == (external >= 0.5))
    return np.where(selected, suggested, external)


def score(features, g, y, fold, local, bases, pair):
    forecasts = {k: {} for k in BASES}
    for i in np.unique(fold):
        t, q = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
        tree = trees(features, g, t, y[t], q)
        for name, ref in bases.items():
            for k, v in proposals(ref[q], local[q], tree).items():
                forecasts[name].setdefault(k, np.full(len(y), np.nan))[q] = v
    result = {}
    for name, ref in bases.items():
        trials = forecasts[name]
        assert np.isfinite(list(trials.values())).all()
        row = {k: booking3_eval.summary(y, g, fold, ref, v) for k, v in trials.items()}
        row["increment_over_trees"] = booking3_eval.summary(y, g, fold, trials["trees"], trials["consensus"])
        v = trials["consensus"]
        row["consensus"]["block_interval"] = paired((g - 1) // 128, y, ref, odds(v) - odds(ref))["interval"]
        result[name] = row
    base = bases["ranked"]
    suggested = forecasts["ranked"]["consensus"]
    external = dict(global_pair=pair, regional=2 * bases["blend"] - pair, payer_age=bases["payer_age"])
    result["transfer"] = {
        name: booking3_eval.summary(y, g, fold, p, transfer(base, suggested, p))
        for name, p in external.items()
    }
    return result


def inputs(key, ids, g, n):
    if key == "new":
        path = booking3.output_dir(False, False, seed=SEED) / "replay.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[:n])
            f = z["fold"]
            np.testing.assert_array_equal(f, booking3.partition(g, n, seed=SEED))
            bases = {k: z[k] for k in BASES}
            pair = z["global_pair"]
            local = z["food_density"]
    else:
        with np.load(CACHE / "food_density.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            local = z[key][:n]
        if key == "aligned":
            with np.load(CACHE / "aligned.npz") as z, np.load(CACHE / "payer_age.npz") as r:
                np.testing.assert_array_equal(z["ids"], ids)
                np.testing.assert_array_equal(r["ids"], ids)
                pair = z["global_pair"][:n]
                f = z["folds"]
                bases = dict(
                    ranked=z["paid"][:n],
                    payer_age=r["aligned"][:n],
                    blend=(z["global_pair"][:n] + z["regional"][:n]) / 2,
                )
            orders, index = np.unique(g[:n], return_inverse=True)
            np.testing.assert_array_equal(
                f, (np.random.default_rng(20261214).permutation(len(orders)) % 4)[index]
            )
        else:
            assert key in ("third", "repeat", "block", "macro")
            opts = dict(blocked=key == "block", repeat=key == "repeat", macro=key == "macro")
            with np.load(booking3.output_dir(**opts) / "comparison.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[:n])
                f = z["fold"]
                np.testing.assert_array_equal(f, booking3.partition(g, n, **opts))
                bases = {k: z[k] for k in BASES}
                pair = z["global_pair"]
    return f, local, bases, pair


def panel(key, features, ids, g, y):
    result = score(features, g, y, *inputs(key, ids, g, len(y)))
    r = result["ranked"]["consensus"]
    print(
        key,
        r["fixed"],
        r["harmed"],
        r["by_fold"],
        r["orders"]["interval"],
        {k: v["net"] for k, v in result["transfer"].items()},
        flush=True,
    )
    if key not in ("new", "aligned", "macro"):
        return {"ranked": {"consensus": r}, "transfer": result["transfer"]}
    return result


def test(features, ids, g, y):
    n = len(y)
    assert (
        sha256(PRIOR / "submission.csv") == "b0c71d1c346afa2238bcd33dcd2e2ea24b2048065ea35680d352855c6e1dfead"
    )
    with np.load(PRIOR / "prediction_packet.npz") as z, np.load(CACHE / "food_density.npz") as f:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(f["ids"], ids)
        parent = replay(z)
        local = f["aligned"][n:]
    np.testing.assert_array_equal(parent >= 0.5, pd.read_csv(PRIOR / "submission.csv").Transported)
    tree = trees(features, g, np.arange(n), y, np.arange(n, len(g)))
    old = []
    policy = json.loads((ROOT / "reports/online_iteration_d14/authorization.json").read_text())
    for step in [*policy["steps"], policy["manual_after_queue"], policy["fourth"]]:
        path = ART / step["proposal"] / "submission.csv"
        assert sha256(path) == step["sha256"]
        v = pd.read_csv(path)
        np.testing.assert_array_equal(v.PassengerId, ids[n:])
        old.append(v.Transported.to_numpy() != (parent >= 0.5))
    result = {}
    for k, v in proposals(parent, local, tree).items():
        flip = (parent >= 0.5) != (v >= 0.5)
        result[k] = dict(
            changed=int(flip.sum()),
            up=int((flip & (v >= 0.5)).sum()),
            overlap_with_first_four=[int((o & flip).sum()) for o in old],
        )
    with np.load(CACHE / "aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        base = z["paid"][n:]

    def selected(v):
        corrected = proposals(base, local, v)["consensus"]
        return (transfer(base, corrected, parent) >= 0.5) != (parent >= 0.5)

    main = selected(tree)
    direct = (proposals(parent, local, tree)["consensus"] >= 0.5) != (parent >= 0.5)
    assert not (direct & main & ((parent >= 0.5) != (base >= 0.5))).any()
    counts = []
    for offset in range(1, 9):
        trial = trees(features, g, np.arange(n), y, np.arange(n, len(g)), offset)
        counts.append(selected(trial))
    result["transfer"] = dict(
        changed=int(main.sum()),
        up=int((main & (local >= 0.5)).sum()),
        original_reference_overlap=int((direct & main).sum()),
        original_reference_already_opposite=int((direct & ((base >= 0.5) != (parent >= 0.5))).sum()),
        overlap_with_first_four=[int((o & main).sum()) for o in old],
        kept_by_seed=np.asarray(counts)[:, main].sum(1).tolist(),
        kept_out_of_eight=np.bincount(np.asarray(counts)[:, main].sum(0), minlength=9).tolist(),
    )
    print("test", result["transfer"], flush=True)
    return result


def run():
    _, y, g, ids = booking3.load_manifest()
    features = matrices(ids)
    result = dict(
        protocol="874604a",
        transfer_protocol="a2eedfc",
        seed=SEED,
        baseline="59789584",
        limits="These are retrainable surrogates. The online baseline is only used on the official query set. Percentiles are ranked independently in each query batch. Only food_density uses the selected corrections.",
    )
    for k in ("aligned", "macro", "third", "repeat", "block", "new"):
        result[k] = panel(k, features, ids, g, y)
    result["test"] = test(features, ids, g, y)
    (REPORT / "confidence_rank.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
