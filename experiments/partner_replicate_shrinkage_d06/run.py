"""Predict the stable part of learned partner evidence from independent replicates."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.partner_counterfactual_d06.run import design, SEEDS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/partner_replicate_shrinkage_d06"
REPORT = ROOT / "reports" / ART.name
SOURCE = ART.parent / "partner_counterfactual_d06"
ARMS = ("stable", "link_specific", "sham_substitution")


def estimates(samples, groups):
    n, reps, k = samples.shape
    group, inv = np.unique(groups, return_inverse=True)
    split = np.random.default_rng(69801).permutation(len(group))[inv] % 2
    output = np.zeros((n, 3))
    slopes = np.zeros(n)
    audit = []
    for bank in (0, 1):
        training = samples[split != bank]
        mean = training.mean(1)
        drift = (training - mean[:, None]).reshape(-1, k)
        within = drift.T @ drift / (len(training) * (reps - 1))
        raw_latent = np.cov(mean.T) - within / reps
        eig, vec = np.linalg.eigh(raw_latent)
        latent = (vec * np.maximum(eig, 0)) @ vec.T
        gain = latent @ np.linalg.pinv(latent + within / reps, hermitian=True)
        center = mean.mean(0)
        take = split == bank
        posterior = center + (samples[take].mean(1) - center) @ gain.T
        slope = latent[0, 1] / latent[1, 1] if latent[1, 1] > 1e-12 else 0.0
        output[take] = np.c_[
            posterior[:, 0],
            posterior[:, 0] - slope * (posterior[:, 1] - center[1]),
            posterior[:, 1],
        ]
        slopes[take] = slope
        audit.append(
            dict(
                rows=len(training),
                mean=center.tolist(),
                within=within.tolist(),
                latent=latent.tolist(),
                gain=gain.tolist(),
                slope=float(slope),
            )
        )
    return output, slopes, split, audit


def generate(tag, data):
    tables, y, ids, g, _ = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.intersect1d(g[t], g[q]).size
    path = SOURCE / (tag + ".npz")
    with np.load(path) as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("labels", y[t]),
            ("ids", ids[q]),
            ("seeds", SEEDS),
        ):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    logits = logit(p)
    samples = (logits[:, [1, 3]] - logits[:, [0]]).transpose(2, 0, 1)
    estimate, slopes, split, audit = estimates(samples, g[q])
    fourth = []
    for i, frame in enumerate(tables):
        cats = [c for c in frame if c in CATEGORIES]
        if i:
            train = Pool(
                frame.iloc[t], y[t], cat_features=cats, group_id=g[t], thread_count=1
            )
            query = frame.iloc[q]
        else:
            train = Pool(
                frame.iloc[t].to_numpy(dtype=object).tolist(),
                label=y[t],
                feature_names=list(frame),
                cat_features=cats,
                thread_count=1,
            )
            train.set_group_id(g[t].tolist())
            query = Pool(
                frame.iloc[q].to_numpy(dtype=object).tolist(),
                feature_names=list(frame),
                cat_features=cats,
                thread_count=1,
            )
        clf = CatBoostClassifier(
            **dict(SETTINGS, thread_count=1, random_seed=9119)
        ).fit(train)
        fourth.append(logit(clf.predict_proba(query, thread_count=1)[:, 1]))
    fourth = np.stack(fourth, axis=1)
    target = fourth[:, 1:] - fourth[:, [0]]
    mean_sham = np.array([audit[b]["mean"][1] for b in split])

    def extract(value):
        return np.c_[
            value[:, 0], value[:, 0] - slopes * (value[:, 1] - mean_sham), value[:, 1]
        ]

    errors = np.stack(
        [
            (v - extract(target)) ** 2
            for v in (estimate, extract(samples[:, 0]), extract(samples.mean(1)))
        ]
    )
    # A sham-channel change is a matched placebo. Real candidates replace the scored real increment.
    original = samples[:, 0, [0, 0, 1]]
    delta = (estimate - original).T
    file = ART / (tag + ".npz")
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        q=q,
        t=t,
        ids=ids[q],
        labels=y[t],
        effects=delta,
        errors=errors,
        source=sha256(path),
        spec=sha256(REPORT / "protocol.json"),
        audit=json.dumps(audit),
    )
    tmp.replace(file)


def forecast(tag, data):
    _, y, ids, _, parents = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    file = ART / (tag + ".npz")
    if not file.exists():
        generate(tag, data)
    with np.load(file) as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("source", sha256(SOURCE / (tag + ".npz"))),
            ("spec", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        errors = z["errors"].transpose(0, 2, 1)
        effect = z["effects"]
        audit = json.loads(z["audit"].item())
    base = parents[int(tag.startswith("alt"))][q]
    return (
        q,
        base,
        replay(base, 0.5, expit(effect), 0.25, 1e-7),
        effect,
        errors,
        audit,
        sha256(file),
    )


def main():
    raw, extra, y, g, ids = features()
    full, _, _, grp, order = manifest(ROOT)
    np.testing.assert_array_equal(grp, g)
    np.testing.assert_array_equal(ids, order)
    _, _, _, views = design(raw, full, g)
    np.testing.assert_allclose(extra, views[0][list(extra)], equal_nan=True)
    id0, y0, parent, known, later = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, id0)
    np.testing.assert_array_equal(y, y0)
    data = (raw, *views), y, ids, g, (parent, alt)
    r = dict(protocol=sha256(REPORT / "protocol.json"), reference="59446939")
    test, base_test, test_move, test_effect, err, r["full_audit"], r["full"] = forecast(
        "full", data
    )
    r["test_changes"] = ((test_move >= 0.5) != (base_test >= 0.5)).sum(1).tolist()
    r["full_seed_mse"] = err.mean(-1).tolist()
    print("full", r["test_changes"], flush=True)
    for prefix, mask in (("fold", known), ("alt", all_rows)):
        batches = []
        r[prefix] = {"folds": {}}
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, base, moved, _, errors, aud, digest = forecast(tag, data)
            net = [comparison(y[q], base, a)["net"] for a in moved]
            r[prefix]["folds"][tag] = dict(net=net, packet=digest, moments=aud)
            print(tag, net, flush=True)
            batches.append((q, base, moved, errors))
        q, base, moved, errors = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(mask))
        r[prefix]["seed_mse"] = errors.mean(-1).tolist()
        for name, sel in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                a: comparison(y[q[sel]], base[sel], p[sel])
                for a, p in zip(ARMS, moved, strict=True)
            }
    r["eligible"] = []
    for i, a in enumerate(ARMS[:2]):
        h, v = [r[k]["overall"][a]["net"] for k in ("fold", "alt")]
        seed_improved = all(
            r[k]["seed_mse"][0][i] < r[k]["seed_mse"][1][i] for k in ("fold", "alt")
        )
        vs_control = any(
            r[k]["overall"][a]["net"] > r[k]["overall"][ARMS[-1]]["net"]
            for k in ("fold", "alt")
        )
        if (
            seed_improved
            and vs_control
            and min(h, v) >= 0
            and h + v > 0
            and r["fold"]["later"][a]["net"] >= 0
            and r["test_changes"][i]
        ):
            r["eligible"].append(a)
    for a in r["eligible"]:
        i = ARMS.index(a)
        freeze(
            ids[test],
            base_test,
            np.full(len(test), 0.5),
            expit(test_effect[i]),
            test_move[i],
            r,
            version="rank_first_partner_replicates_" + a,
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
