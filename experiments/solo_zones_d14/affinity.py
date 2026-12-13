"""Allow each passenger to respond differently to the same cabin interval.

The tree never sees cabin numbers, side or booking IDs. Every training
offset comes from a model excluding that booking. Each deck/side gets
its own integrated range. Fit the passenger response by marginal likelihood.
"""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.cabin_party_d14.worker import ART, TAGS, load_manifest, split, FEES
from experiments.solo_zones_d14.run import LEVELS, LENGTHS, posterior, check
from experiments.fmixed_d14.run import setup, inner_teacher
from experiments.local_d14.evaluate import odds, compare

OUT = ART / "solo_zones_d14"


def inputs(x, g):
    amounts = x[FEES].fillna(0).to_numpy()
    total = amounts.sum(1)
    norm = amounts / (1 + total[:, None])
    party = np.bincount(g)[g]
    paid = total > 0
    age = x.Age.fillna(27.0).to_numpy()
    demographics = pd.get_dummies(
        x[["HomePlanet", "Deck", "CryoSleep", "VIP", "Destination"]], dummy_na=True, dtype=float
    ).to_numpy()
    party_paid = np.bincount(g, weights=paid)[g] - paid
    fields = np.c_[
        demographics,
        party,
        party_paid,
        x.Age.to_numpy(),
        x[FEES].to_numpy(),
        x.TotalPaid.to_numpy(),
        amounts[:, 1:3].sum(1),
        amounts[:, [0, 3, 4]].sum(1),
        norm,
        (amounts > 0).sum(1),
    ]
    z = np.c_[
        np.full(len(g), 0.4),
        0.25 * demographics,
        0.2 * (party == 1),
        0.25 * paid,
        0.2 * (age <= 12),
        0.12 * (age - 25.0) / 15.0,
        0.18 * np.log1p(amounts) / 6.0,
        0.35 * norm,
        0.15 * (party_paid > 0),
    ]
    return fields, z


def fit_offsets(x, g, y, t, q):
    from catboost import CatBoostClassifier

    inner = inner_teacher(x, g, y, t)
    tree = CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        thread_count=1,
        random_seed=441,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(x[t], y[t])
    holdout = tree.predict_proba(x[q], thread_count=1)[:, 1]
    return odds(np.r_[inner[t], holdout])


def organize(lanes, pos):
    chunks = []
    for lane in np.unique(lanes):
        idx = np.flatnonzero(lanes == lane)
        # Use eight-cabin bins, with hazard measured in cabin units.
        a, code = np.unique(np.floor(pos[idx] / 8) * 8, return_inverse=True)
        keep = np.exp(-np.diff(a)[:, None, None] / LENGTHS[None, :, None])
        chunks.append((idx, code, keep))
    return chunks


def loss(z, base, y, parts, beta):
    d = z.shape[1]
    center = base + z @ beta[:d]
    extra = bool(len(beta) > d)
    slope = np.tanh(z @ beta[d:]) if extra else np.zeros(len(base))
    logits = center[:, None] + (1 + slope[:, None]) * LEVELS
    prob = expit(logits)
    # Missing emissions in the test portion contribute a likelihood of 1.
    em = np.zeros_like(logits)
    em[: len(y)] = -np.logaddexp(0, (1.0 - 2 * y[:, None]) * logits[: len(y)])
    weights = np.empty_like(prob)
    ll = 0.0
    for idx, code, keep in parts:
        a = np.zeros((len(keep) + 1, len(LEVELS)))
        np.add.at(a, code, em[idx])
        value, post, _ = posterior(np.exp(a), keep)
        ll += value
        weights[idx] = post[code]
    pred = (weights * prob).sum(1)
    n = len(y)
    error = pred[:n] - y
    gradient = z[:n].T @ error
    if extra:
        residual = (prob[:n] - y[:, None]) * weights[:n]
        gradient = np.r_[gradient, z[:n].T @ ((residual @ LEVELS) * (1.0 - slope[:n] ** 2))]
    return 0.5 * (beta @ beta) - ll, beta + gradient, pred[n:], center[n:], 1 + slope[n:]


def solve(z, base, truth, lanes, pos):
    n = len(truth)
    areas = organize(lanes[:n], pos[:n])
    together = organize(lanes, pos)

    def fn(beta):
        return loss(z[:n], base[:n], truth, areas, beta)[:2]

    def optimize(start):
        result = minimize(fn, start, jac=True, method="L-BFGS-B", options=dict(maxiter=140, ftol=1e-9))
        assert result.success, result.message
        p, h, s = loss(z, base, truth, together, result.x)[2:]
        assert np.all((0 < p) & (p < 1))
        return result.x, odds(p), h, s

    b, flat, h0, _ = optimize(np.zeros(z.shape[1]))
    _, responsive, h1, scaled = optimize(np.r_[b, np.zeros(len(b))])
    return np.stack([flat, h0, responsive, h1, scaled])


def forecasts():
    x, y, g, ids = load_manifest()
    a, z = inputs(x, g)
    lanes = (x.Deck + x.Side).fillna("?").to_numpy(str)
    position = x.CabinNumber.to_numpy()
    valid = np.isfinite(position)
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        t, q = t[valid[t]], q[valid[q]]
        offset = fit_offsets(a, g, y, t, q)
        idx = np.r_[t, q]
        design = np.c_[z[idx], 0.17 * offset, 0.2 * np.abs(offset)]
        v = solve(design, offset, y[t], lanes[idx], position[idx])
        np.savez_compressed(
            OUT / f"response_{tag}.npz", t=t, q=q, ids=ids[q], labels=y[t], raw=offset[len(t) :], v=v
        )
        print(tag, len(q), np.round(np.quantile(v[-1], [0.1, 0.5, 0.9]), 2).tolist(), flush=True)


def read():
    ids, g, y, refs, parts = setup()
    x, truth, group, passengers = load_manifest()
    n = len(y)
    for real, stored in [(ids, passengers), (g, group), (y, truth)]:
        np.testing.assert_array_equal(real, stored)
    valid = x.CabinNumber.notna().to_numpy()
    pred = {k: np.full((6, len(p)), np.nan) for k, p in refs.items() if k != "strong"}
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < n and not np.intersect1d(g[t], g[q]).size
        t, q = t[valid[t]], q[valid[q]]
        k = tag[:-1] if tag != "full" else "test"
        idx = q if k != "test" else q - n
        with np.load(OUT / f"response_{tag}.npz") as z:
            for col, v in dict(labels=y[t], t=t, q=q, ids=ids[q]).items():
                np.testing.assert_array_equal(z[col], v)
            assert np.isnan(pred[k][:, idx]).all()
            pred[k][:, idx] = np.vstack([z["v"], z["raw"]])
    pred["strong"] = pred["fresh"]
    for k, p in refs.items():
        need = valid[n:] if k == "test" else valid[:n]
        np.testing.assert_array_equal(np.isfinite(pred[k]).all(0), need & np.isfinite(p))
    return x, ids, g, y, refs, parts, pred


def evaluate():
    x, ids, g, y, refs, parts, pred = read()
    n = len(y)
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    solo = np.bincount(g)[g] == 1
    paid = x[FEES].gt(0).any(axis=1).to_numpy()
    results = {}
    for k, p in refs.items():
        sel = slice(n, None) if k == "test" else slice(None, n)
        uniform, base0, adaptive, base1, scale, tree = pred[k]
        fixed = uniform - base0
        local = adaptive - base1
        contrast = local - fixed
        gap = adaptive - odds(p)
        effects = dict(
            direct=gap,
            location=local,
            constant=fixed,
            response=adaptive - uniform,
            interaction=contrast,
            agreed=np.where(contrast * gap > 0, np.sign(gap) * np.minimum(abs(gap), abs(contrast)), 0.0),
        )
        cohorts = dict(all=np.ones(len(g), bool), solo=solo, paid=paid, unpaid=~paid)
        for scope, gate in cohorts.items():
            use = gate[sel] & np.isfinite(adaptive)
            for name, d in effects.items():
                row = results.setdefault(scope + "_" + name, {})
                shift = np.where(use, 0.5 * d, 0.0)
                if k == "test":
                    flip = (odds(p) + shift >= 0) != (p >= 0.5)
                    row[k] = int(flip.sum())
                else:
                    r = compare(y, p, shift, np.flatnonzero(use))
                    r["by_fold"] = [compare(y, p, shift, q)["net"] for q in parts[k]]
                    assert sum(r["by_fold"]) == r["net"]
                    r["common_repairs"] = compare(y, p, shift, np.flatnonzero(common))["fixed"]
                    row[k] = r
        if k != "test":
            idx = np.flatnonzero(np.isfinite(adaptive))
            for name, u in dict(tree=tree, uniform=uniform).items():
                results.setdefault("adaptive_vs_" + name, {})[k] = compare(y, expit(u), adaptive - u, idx)
    # As a diagnostic, look for any positive full replacement by deck and payment status.
    deck_rows = {}
    for deck in "ABCDEFG":
        for status in (False, True):
            use = (x.Deck.eq(deck).fillna(False).to_numpy(bool) & (paid == status))[:n]
            metrics = {}
            for key in parts:
                p = refs[key]
                active = use & np.isfinite(pred[key][2])
                metrics[key] = compare(y, p, pred[key][2] - odds(p), np.flatnonzero(active))
            deck_rows[deck + ("_paid" if status else "_unpaid")] = metrics
    results["full_replace_by_deck"] = deck_rows
    (OUT / "response.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, row in results.items():
        if name == "full_replace_by_deck":
            continue
        print(name, *[(row[k]["net"], row[k]["log_gain"]) for k in parts], row.get("test"))


if __name__ == "__main__":
    with threadpool_limits(1):
        check()
        forecasts()
        evaluate()
