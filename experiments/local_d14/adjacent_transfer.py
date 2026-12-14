"""Test conditional G-deck corrections at a reduced log-odds margin. Local export only."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.local_d14 import adjacent_solo, adjacent_party
from experiments.local_d14.child_gap import PANELS
from experiments.local_d14.ratio_extension import training_only
from experiments.local_d14.roster_contrasts import (
    ART,
    ROOT,
    REPORT,
    SCORES,
    archive,
    compare,
    odds,
    paired,
    sha256,
    signals,
)
from experiments.roster_cells_d14.audit import audit
from experiments.fmixed_d14.run import inner_teacher
from experiments.solo_zones_d14.affinity import inputs
from full_roster_booking_validation_n23 import predictor
from online_iteration_d11 import freeze

SEED = 20270116
METHOD = "On 59789584, use the negative part of the adult solo port shift. For a nonzero shift, halve the original logit and add the shift, changing the result only in the direction of the shift."
EXTRA = " Apply the same rule separately with the positive part of the G-deck party shift."


def fields(x, g, bank=None):
    a = adjacent_solo.field(x, g, bank=bank)[0]
    b = adjacent_party.field(x, g, bank=bank)
    assert not np.any(a * b)
    return np.stack([a, b])


def change(b, raw, joint, scale=0.5):
    z = np.minimum(raw[0], 0.0)
    if joint:
        z = z + np.maximum(raw[1], 0.0)
    d = z + (scale - 1) * odds(b)
    return np.where(np.isfinite(b), np.where(z * d > 0, d, 0.0), np.nan)


def extra_checks(x, y, g, ids, z):
    n = len(y)
    data = pd.read_csv(ROOT / "data/official/train.csv").drop(columns=["Transported", "Name"])
    np.testing.assert_array_equal(data.PassengerId, ids[:n])
    models = {k: predictor(k, data, y.astype(bool)) for k in ("cat", "budget")}
    pred = {k: np.full(n, np.nan) for k in models}
    raw = np.full((2, n), np.nan)
    features = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    folds = []
    for i, (t, q) in enumerate(GroupKFold(6, shuffle=True, random_state=SEED).split(y, groups=g[:n])):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(raw[:, q]).all()
        p = inner_teacher(features, g, y, t)[t]
        a = z[:, t]
        slope = (a @ (y[t] - p)) / (16 + a**2 @ (p * (1 - p)))
        raw[:, q] = slope[:, None] * z[:, q]
        for k, f in models.items():
            pred[k][q] = f(t, q, i)
        folds.append(q)
    assert np.isfinite(raw).all() and all(np.isfinite(p).all() for p in pred.values())
    return pred, raw, folds


def measure(y, g, b, raw, joint, folds, counts):
    change1 = change(b, raw, joint)
    valid = np.flatnonzero(np.isfinite(b))
    result = compare(y, b, change1, valid)
    result["orders"] = paired(g, y, b, change1)
    result["blocks64"] = paired((g - 1) // 64, y, b, change1)
    if folds:
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), valid)
        result["fold_net"] = [compare(y, b, change1, q)["net"] for q in folds]
        assert sum(result["fold_net"]) == result["net"]
    split = []
    for old in [True, False]:
        q = valid[(b[valid] >= 0.5) == old]
        m = compare(y, b, change1, q)
        split.append([m["fixed"], m["harmed"]])
    result["down_up_fixed_harmed"] = split
    corrected, damaged = np.array(split).T
    result["weighted_net"] = (
        float(np.round(counts @ ((corrected - damaged) / np.maximum(corrected + damaged, 1)), 3))
        if np.all((corrected + damaged > 0) | (counts == 0))
        else None
    )
    return result


def refit_counts(z, g, blocks, b, joint):
    # Keep the inner probabilities fixed and resample whole training orders.
    t, q, d, w = next(block[1:] for block in blocks if block[0] == "full")
    groups, order = np.unique(g[t], return_inverse=True)
    u, v = z[:, t] * d, z[:, t] ** 2 * w
    terms = np.stack([np.bincount(order, weights=val) for val in [*u, *v]])
    rng = np.random.default_rng(SEED)
    slopes = []
    for _ in range(16):
        draws = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=64)
        a, b1, c, d1 = terms @ draws.T
        slopes.append(np.array([a / (16 + c), b1 / (16 + d1)]))
    slopes = np.hstack(slopes)
    moves = np.zeros((slopes.shape[1], len(b)), bool)
    for i, m in enumerate(slopes.T):
        moves[i] = ((odds(b) + change(b, m[:, None] * z[:, q], joint)) >= 0) != (b >= 0.5)
    return moves.mean(0)


def run():
    x, y, g, ids, refs, _, blocks = adjacent_solo.load()
    n = len(y)
    z = fields(x, g)
    part, test = signals(z, blocks, n, 16)
    restrict = [training_only(len(g), lambda t: fields(x, g, t)[j], blocks, n)[0] for j in range(2)]
    roster = signals(fields(x, g, np.arange(len(g)) < n), blocks, n, 16)[0]
    b = refs["legacy"][n:]
    with np.load(ART / "local_d14/reference.npz") as ref:
        np.testing.assert_array_equal(ref["ids"], ids)
        np.testing.assert_allclose(ref["primary"][n:], b, atol=1e-12, rtol=0)
    rerouted = audit()[1]
    extra, raw, folds = extra_checks(x, y, g, ids, z)
    history = archive(ids[n:])
    # Recreate the history as of candidate selection, before attempt four.
    for attempt in (ROOT / "reports/online_iteration_d14/attempts").glob("*.json"):
        record = json.loads(attempt.read_text())
        if record["batch_number"] > 3:
            continue
        path = ART / record["proposal"] / "submission.csv"
        assert sha256(path) == record["sha256"]
        history[sha256(path)] = pd.read_csv(path).Transported.to_numpy()
    assert len(history) == 235
    for joint, tag in [(False, "port_margin"), (True, "adjacent_margin")]:
        method = METHOD + (EXTRA if joint else "")
        delta = change(b, test, joint)
        label = odds(b) + delta >= 0
        flip = label != (b >= 0.5)
        counts = np.array([(flip & ~label).sum(), (flip & label).sum()])
        np.testing.assert_array_equal(counts, [15, 4 if joint else 0])
        support = refit_counts(z, g, blocks, b, joint)
        stats = {}
        check = {}
        for k in [*PANELS, "legacy", "alternate", "rerouted"]:
            ix = "legacy" if k == "rerouted" else k
            base = rerouted if k == "rerouted" else refs[k][:n]
            foldname = {"legacy": "fold", "alternate": "alt", "aligned": "fresh"}.get(ix, ix)
            groups = [q for name, _, q, _, _ in blocks if name == foldname]
            val = np.flatnonzero(np.isfinite(base))
            stats[k] = measure(y, g, base, part[ix], joint, groups, counts)
            checks = {}
            for item, shifts, s in [
                ("no_test", roster[ix], 0.5),
                ("train_only", np.stack([v[ix] for v in restrict]), 0.5),
            ] + [(str(s), part[ix], s) for s in [0.4, 0.45, 0.55, 0.6, 1.0]]:
                m = compare(y, base, change(base, shifts, joint, s), val)
                checks[item] = [m["net"], m["log_gain"]]
            check[k] = checks
        for k, p in extra.items():
            stats[k] = measure(y, g, p, raw, joint, folds, counts)
        stability = {}
        for s in [0.4, 0.45, 0.55, 0.6, 1.0]:
            alt = (odds(b) + change(b, test, joint, s) >= 0) != (b >= 0.5)
            stability[str(s)] = dict(withdrawn=int((flip & ~alt).sum()), added=int((~flip & alt).sum()))
        near = min(int((label != v).sum()) for v in history.values())
        assert near > 0
        stress = dict(
            changed=int(flip.sum()),
            down_up=counts.tolist(),
            nearest_submitted=near,
            by_scale=stability,
            refit_probability_quantiles=np.quantile(support[flip], [0, 0.25, 0.5, 0.75, 1]).tolist(),
            below_75=int((support[flip] < 0.75).sum()),
            outside_at_least_25=int((support[~flip] >= 0.25).sum()),
        )
        source = [adjacent_solo.SOURCE, ART / "local_d14/reference.npz", SCORES]
        limits = "Selected on reused labels including direction and margin. Historical proxy lacks 161 rows and has cross-fold calibration risk. The extra models use new booking partitions, not new labels. Order resampling reuses inner probabilities. Complete unlabeled manifest needed for adjacency."
        report = dict(
            method=method,
            limits=limits,
            seed=SEED,
            validation=stats,
            controls=check,
            control_fields=["net", "log_gain"],
            test=stress,
        )
        path = REPORT / (tag + ".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        results = {k: [r["net"], r["log_gain"]] for k, r in stats.items()}
        print(tag, results, stress, flush=True)
        packet = dict(
            ids=ids[n:], parent=b, old=np.full(len(b), 0.5), new=expit(delta), weight=1.0, recipe="increment"
        )
        evidence = dict(
            reference="59789584",
            method=method,
            exploratory=True,
            sources={str(p.relative_to(ROOT)): sha256(p) for p in [*source, path]},
            net_and_log_gain=results,
        )
        name = freeze(tag, packet, evidence, batch="d14")
        np.testing.assert_array_equal(pd.read_csv(ART / name / "submission.csv").Transported, label)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
