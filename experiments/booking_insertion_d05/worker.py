"""Estimate the evidence for a passenger's observed position among traveling companions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostClassifier, Pool
from experiments.booking_subset_energy_d05.design import inputs, receipt_fields
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "booking_insertion_d05"
REPORT = ROOT / "reports" / OUT.name


def table(ids, parts, randomize=False):
    groups = pd.Series(np.arange(len(ids))).groupby(ids.astype("U4"), sort=True).agg(list)
    reg, cats, age, fees = parts
    focal = []
    actual = []
    tables = []
    rng = np.random.default_rng(5829)
    for n in sorted({len(v) for v in groups if len(v) > 1}):
        m = np.stack([v for v in groups if len(v) == n])
        if randomize:
            m = np.take_along_axis(m, rng.random(m.shape).argsort(axis=1), axis=1)
        billed, _, _ = receipt_fields(fees[m])
        individual = np.concatenate([reg[m], billed], axis=-1)
        for p in range(n):
            peer = np.delete(np.arange(n), p)
            attrs = individual[:, peer]
            same = (cats[m[:, peer]] == cats[m[:, p, None]]) & (cats[m[:, peer]] != "?")
            contrasts = np.concatenate([attrs - individual[:, p, None], same], axis=2)
            # Every slot for this focal member shares the same ordered list of peers.
            base = np.column_stack([individual[:, p], attrs.mean(1), attrs[:, 0], attrs[:, -1]])
            records = []
            for j in range(n):
                missing = np.zeros_like(contrasts[:, 0])
                left = contrasts[:, j - 1] if j else missing
                right = contrasts[:, j] if j < n - 1 else missing
                pre = contrasts[:, :j].mean(1) if j else missing
                post = contrasts[:, j:].mean(1) if j < n - 1 else missing
                records.append(
                    np.column_stack(
                        [
                            base,
                            np.broadcast_to([n, j / (n - 1), j == 0, j == n - 1], (len(m), 4)),
                            left,
                            right,
                            pre - post,
                        ]
                    )
                )
            tables.append(np.stack(records, axis=1).reshape(len(m) * n, -1))
            focal.append(np.repeat(m[:, p], n))
            actual.append(np.tile(np.arange(n) == p, len(m)))
    return np.concatenate(focal), np.concatenate(actual), np.concatenate(tables).astype(np.float32)


def fit(training, held, t, q, y):
    focal, real, features = training
    sub = np.isin(focal, t)
    assert sub.any()
    tr = focal[sub]
    xx = features[sub]
    target = real[sub]
    focus, yes, xt = held
    take = np.isin(focus, q)
    focus, yes, xt = focus[take], yes[take], xt[take]
    qrows = focus[yes]
    labels = y[tr]
    np.testing.assert_array_equal(np.sort(np.unique(focus)), np.sort(qrows))
    starts = np.r_[0, np.flatnonzero(focus[1:] != focus[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(yes)])
    np.testing.assert_array_equal(np.add.reduceat(yes, starts), np.ones(len(starts)))

    def normalize(logits):
        score = logits - np.repeat(np.maximum.reduceat(logits, starts), lengths)
        mass = np.exp(score)
        return mass / np.repeat(np.add.reduceat(mass, starts), lengths)

    tree = dict(
        iterations=290,
        depth=5,
        learning_rate=0.045,
        random_seed=765,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    binary = CatBoostClassifier(**tree)
    binary.fit(xx[target], labels[target])
    posterior = binary.predict_proba(xt)[:, 1]
    rank = CatBoostRanker(**tree, loss_function="QuerySoftMax")
    group = np.cumsum(np.r_[True, tr[1:] != tr[:-1]])
    assert len(np.unique(tr)) == len(np.unique(group))
    rank.fit(Pool(xx, label=target.astype(float), group_id=group))
    marginal = normalize(rank.predict(xt, thread_count=2))
    np.testing.assert_allclose(np.add.reduceat(marginal, starts), 1.0, atol=1e-12)
    base = np.add.reduceat(posterior * marginal, starts)
    rank = CatBoostRanker(**tree, loss_function="QuerySoftMax")
    rank.fit(Pool(np.column_stack([xx, labels]), label=target.astype(float), group_id=group))
    likelihood = []
    for c in (0.0, 1.0):
        pr = normalize(rank.predict(np.column_stack([xt, np.full(len(xt), c)]), thread_count=2))
        np.testing.assert_allclose(np.add.reduceat(pr, starts), 1.0, atol=1e-12)
        likelihood.append(pr[yes])
    order = np.argsort(qrows)
    return qrows[order], np.stack([base, posterior[yes], marginal[yes], *likelihood])[:, order]


def run(tags):
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    data = [table(ids, parts, rand) for rand in (False, True)]
    for tag in tags:
        with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
            t, q = z["train"], z["q"]
        assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
        path = OUT / f"{tag}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["labels"], y[t])
                assert z["protocol"].item() == sha256(REPORT / "protocol.json")
            continue
        output = []
        expected = None
        for training in data:
            ix, p = fit(training, data[0], t, q, y)
            if expected is None:
                expected = ix
            else:
                np.testing.assert_array_equal(ix, expected)
            output.append(p)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            labels=y[t],
            ids=ids[ix],
            active=ix,
            p=output,
            protocol=sha256(REPORT / "protocol.json"),
        )
        tmp.replace(path)
        print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    run(sys.argv[1:])
