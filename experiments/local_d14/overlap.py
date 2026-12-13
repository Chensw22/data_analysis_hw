"""A full-coverage comparison using three sets of out-of-booking predictions.

Use the test predictions refitted on all labeled rows for the global model.
For four-fold regional predictions compare each fit only to its own test
inference. Do not fit any weights on the mixed out-of-fold predictions.
"""

import numpy as np
import pandas as pd

from experiments.local_d14.evaluate import ART
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.lightpfn_d02.run import DESIGN
from experiments.zone_d14.regional import CACHED


def global_predictions(ids, g, y):
    n = len(y)
    src = ART / "causilo_seed17771_d02"
    pair = np.full((2, len(g)), np.nan)
    with np.load(DESIGN / "design.npz") as z:
        for name, value in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(value, z[name])
        folds, reserved = z["folds"][0], z["reserved"]
    for k in range(5):
        t = np.flatnonzero((folds[:n] != k) & ~reserved[:n])
        q = np.flatnonzero(folds == k)
        assert not np.intersect1d(g[t], g[q]).size
        with np.load(ART / f"causilo_full_d02/fold{k}.npz") as a, np.load(src / f"fold{k}.npz") as b:
            for z in (a, b):
                np.testing.assert_array_equal(z["ids"], ids[q])
                np.testing.assert_array_equal(z["train"], t)
            assert np.isnan(pair[:, q]).all()
            pair[:, q] = a["p"], b["probability"]
    with np.load(src / "aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_allclose(pair.mean(0), z["mean_441_17771"], atol=1e-7, rtol=0)
    # The last fold also contains test passengers, but excludes the reserved
    # orders from the donor pool. Replace those predictions with full fits.
    first = pd.read_csv(ART / "causilo_fullfit_d02/full_fit_probabilities.csv")
    mean = pd.read_csv(src / "mean_441_17771_fullfit_probabilities.csv")
    np.testing.assert_array_equal(ids[n:], first.PassengerId)
    np.testing.assert_array_equal(ids[n:], mean.PassengerId)
    with np.load(src / "fullfit.npz") as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        np.testing.assert_array_equal(z["train"], np.arange(n))
        pair[:, n:] = first.probability, z["probability"]
    assert not np.intersect1d(g[:n], g[n:]).size
    np.testing.assert_allclose(pair[:, n:].mean(0), mean.probability, atol=1e-12, rtol=0)
    return pair.mean(0)


def regional_predictions(ids, g, y):
    n = len(y)
    other = np.full(len(g), np.nan)
    fresh = np.full(n, np.nan)
    test = np.full((4, len(g) - n), np.nan)
    for k in range(5):
        t, q = get_rows(f"alt{k}")
        path = ART / f"independent_booking_partition_d05/fold{k}_context_reference.npz"
        with np.load(path) as z:
            for name, v in dict(t=t, q=q, ids=ids[q], labels=y[t], support_labels=y[z["support"]]).items():
                np.testing.assert_array_equal(z[name], v)
            assert not np.intersect1d(g[t], g[q]).size and np.isin(z["support"], t).all()
            assert np.isnan(other[q]).all()
            other[q] = z["causal"]
    for c in range(6):
        with np.load(CACHED / f"full_cluster{c}.npz") as z:
            t, q = z["train"], z["query"]
            assert t.max() < n <= q.min() and not np.intersect1d(g[t], g[q]).size
            assert np.isnan(other[q]).all()
            other[q] = z["p"]
    root = ART / "replication_d14"
    for k in range(4):
        with np.load(root / f"fold{k}.npz") as z:
            t, h = z["t"], z["q"]
            np.testing.assert_array_equal(z["ids"], ids[h])
        assert not np.intersect1d(g[t], g[h]).size
        for c in range(6):
            path = f"regional_{k}_{c}.npz"
            with np.load(root / path) as z, np.load(root / "test" / path) as b:
                np.testing.assert_array_equal(z["train"], b["train"])
                q = z["query"]
                assert np.isin(q, h).all() and np.isin(z["train"], t).all() and np.isnan(fresh[q]).all()
                fresh[q] = z["p"]
                where = b["query"] - n
                assert where.min() >= 0 and np.isnan(test[k, where]).all()
                test[k, where] = b["p"]
    assert all(np.isfinite(p).all() for p in (other, fresh, test))
    return other, np.r_[fresh, test.mean(0)]


def panels(ids, g, y):
    ordinary = global_predictions(ids, g, y)
    alternate, regional = regional_predictions(ids, g, y)
    values = dict(
        global_pair=ordinary,
        alt_region=alternate,
        four_region=regional,
        equal_pair=(ordinary + regional) / 2,
        equal_three=(ordinary + regional + alternate) / 3,
    )
    for p in values.values():
        assert p.shape == ids.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return values


def shortlist(s):
    from experiments.local_d14.evaluate import MODELS, SEEDS, odds
    from experiments.zone_d14.paid import masks, routed_predictions
    from experiments.zone_d14.run import graph

    ids, g, y, _, refs, _ = s
    n = len(y)
    routed = routed_predictions(s)
    party = graph(ids, g, 0.5)[2]["party"]
    up, down = masks(ids)
    files = sorted(file for file in (ART / "local_d14/shortlist").glob("*.csv") if int(file.name[:2]) <= 14)
    assert len(files) == 14
    output = {}
    for part, base in refs.items():

        def field(name, part=part):
            with np.load(ART / (name + ".npz")) as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                return np.concatenate((z[part], z["delta"]))

        bills = field(MODELS["censor"]) + field(MODELS["retail"])
        complement = bills + field(MODELS["party"])
        stack = complement + field(MODELS["local"])
        pooled = np.mean([bills] + [field(f"local_d14/bills_{seed}").sum(1) for seed in SEEDS], 0)
        zone = field("zone_d14/joint_party")
        gap = odds(routed[part]) - odds(base)
        regional = zone + 0.25 * party * gap
        higher = 0.75 * up * np.maximum(gap, 0)
        paid = higher + down * np.minimum(gap, 0)
        combined = bills + 0.75 * up * np.maximum(gap - bills, 0)
        shifts = np.stack(
            [
                bills,
                complement,
                stack,
                pooled,
                zone,
                bills + zone,
                regional,
                regional + bills,
                paid,
                paid + regional,
                higher,
                combined,
                zone + higher,
                zone + combined,
            ]
        )
        valid = np.isfinite(base[:n])
        assert np.isfinite(shifts[:, :n][:, valid]).all()
        labels = odds(base) + shifts >= 0
        if part == "fold":
            union = np.any(labels[:, n:] != (base[n:] >= 0.5), axis=0)
            assert union.sum() == 89
            for v, path in zip(labels, files, strict=True):
                table = pd.read_csv(path)
                np.testing.assert_array_equal(table.PassengerId, ids[n:])
                np.testing.assert_array_equal(v[n:], table.Transported)
        output[part] = labels[:, :n]
    return output


def audit():
    import json
    from experiments.local_d14.evaluate import REPORT, compare, odds
    from experiments.zone_d14.run import data, FEES
    from experiments.zone_d14.paid import fresh
    from experiments.lightpfn_d02.run import load_manifest

    s = data()
    ids, g, y, _, refs, _ = s
    n = len(y)
    raw = panels(ids, g, y)
    base = refs["fold"]
    valid = np.isfinite(base[:n])
    q = np.flatnonzero(valid)
    missing = np.flatnonzero(~valid)
    four = fresh()[0]
    common = valid.copy()
    for v in (base, refs["alt"], four):
        common &= (v[:n] >= 0.5) != y
    candidates = shortlist(s)
    success = {k: labels == y for k, labels in candidates.items()}
    edits = (candidates["fold"] != (base[:n] >= 0.5)).any(0) & valid
    fixed = edits & ((base[:n] >= 0.5) != y)
    still = common & ~fixed
    f, _, _, order = load_manifest()
    np.testing.assert_array_equal(ids, order)
    paid = f[FEES].gt(0).any(axis=1).to_numpy()[:n]
    deck = f.Deck.fillna("?").to_numpy()[:n]
    stricter = common.copy()
    for k in ("global_pair", "alt_region", "four_region"):
        stricter &= (raw[k][:n] >= 0.5) != y
    result = dict(
        scope="Descriptive screen only. All arms reuse the outcomes. Full-coverage references exclude the evaluated booking in each constituent, use fixed equal weights and include 161 passengers not covered by the historical replay.",
        covered=len(q),
        main_errors=int(np.sum((base[q] >= 0.5) != y[q])),
        common_definition="Historical primary, alternate and four-fold reference wrong on the same passenger",
        common=int(common.sum()),
        union=dict(
            changed=int(edits.sum()),
            fixed=int(fixed.sum()),
            harmed=int((edits & ~fixed).sum()),
            common_fixed=int((common & fixed).sum()),
            still_common=int(still.sum()),
            same_candidate_on_both=int((common & (success["fold"] & success["alt"]).any(0)).sum()),
            unbilled_G=int((still & ~paid & (deck == "G")).sum()),
            paid_F=int((still & paid & (deck == "F")).sum()),
        ),
        common_fixed_by_candidate=success["fold"][:, common].sum(1).tolist(),
        plus_three_causilo_references=dict(common=int(stricter.sum()), fixed=int((stricter & fixed).sum())),
        references={},
    )
    for name, v in raw.items():
        change = odds(v) - odds(base)
        report = compare(y, base, change, q)
        report.update(
            correct_full=int(np.sum((v[:n] >= 0.5) == y)),
            correct_omitted=int(np.sum((v[missing] >= 0.5) == y[missing])),
            changed_test=int(np.sum((v[n:] >= 0.5) != (base[n:] >= 0.5))),
            net_by_logit_weight={
                str(w): compare(y, base, w * change, q)["net"] for w in (0.25, 0.5, 0.75, 1.0)
            },
        )
        result["references"][name] = report
    print(result)
    (REPORT / "overlap.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        audit()
