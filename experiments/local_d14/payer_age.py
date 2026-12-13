"""Check age brackets and billing concentration on booking-held predictions."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import FEES
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, compare, odds
from experiments.local_d14.itinerary import training
from experiments.local_d14.payer_bracket import OUT, SEED, WEIGHT, load_manifest, profiles, path, queries
from experiments.local_d14.small_charges import export
from experiments.zone_d14.assess import paired
from scored_neighborhood_incumbent import proxy, adjustments


def populations(x, c):
    age = x.Age.fillna(80).to_numpy(int)
    paid = c < 4
    teen = paid & (age >= 13) & (age < 18)
    young = paid & (age >= 18) & (age < 25)
    focus = (c == 0) | (c == 2)
    f = paid & x.Deck.eq("F").to_numpy(bool, na_value=False)
    v = x[FEES].fillna(0).to_numpy(float)
    amount = v.sum(1)
    minor = np.minimum(v[:, 1:3].sum(1), v[:, [0, 3, 4]].sum(1))
    assert np.array_equal(amount > 0, paid)
    concentrated = minor <= 0.05 * amount
    cases = {}
    for name, m in (("teen", teen), ("young", young)):
        for k, u in dict(
            all=paid,
            focus=focus,
            major=concentrated,
            focus_major=focus & concentrated,
            focus_mixed=focus & ~concentrated,
            focus_single=focus & (minor == 0),
            focus_known=focus & concentrated & x[FEES].notna().all(axis=1).to_numpy(),
            deck_F=f,
            deck_F_major=f & concentrated,
            focus_wide=focus & (minor <= 0.10 * amount),
            focus_service=focus & concentrated & (v[:, 1:3].sum(1) == minor),
            focus_service_only=focus & (v[:, 1:3].sum(1) == 0),
            focus_retail=focus & concentrated & (v[:, 1:3].sum(1) > minor),
            single=minor == 0,
            wide=minor <= 0.10 * amount,
            known=concentrated & x[FEES].notna().all(axis=1).to_numpy(),
        ).items():
            cases[name + "_" + k] = m & u
    return cases, teen, young, focus, concentrated


def read(tag, ids, g, y, cell):
    t, q = queries(tag, cell)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    with np.load(path(tag)) as z, np.load(OUT / (tag + ".npz")) as raw:
        for key, val in dict(t=t, labels=y[t], weights=WEIGHT).items():
            for a in (z, raw):
                np.testing.assert_array_equal(a[key], val)
        keep = cell[raw["q"]] < 4
        np.testing.assert_array_equal(raw["q"][keep], q)
        for key, val in dict(q=q, ids=ids[q], seed=SEED).items():
            np.testing.assert_array_equal(z[key], val)
        np.testing.assert_array_equal(raw["ids"][keep], ids[q])
        return q, raw["pred"][1, keep], z["pred"], int(z["peak"])


def panels(x, y, g, ids, cell, cases):
    keys = list(cases)
    masks = np.stack(list(cases.values())).astype(float)
    offsets = {}
    inner = {}
    raw = []
    for key, t, q, h in training(x, y, g):
        train = masks[:, t]
        grad = train @ (y[t] - h[t])
        weight = train @ (h[t] * (1 - h[t]))
        j = len(inner.setdefault(key, []))
        inner[key].append((t, q, h[t]))
        tag = key + str(j) if key != "full" else key
        ix, p, b, peak = read(tag, ids, g, y, cell)
        np.testing.assert_array_equal(ix, q[cell[q] < 4])
        if key != "full":
            row = compare(y[ix], p, odds(b) - odds(p), np.arange(len(p)))
            raw.append(dict(tag=tag, peak_mib=peak, **row))
        dest = offsets.setdefault(key, {})

        def add(name, v):
            d = dest.setdefault(name, np.full(len(ids), np.nan))
            assert np.isnan(d[q]).all()
            d[q] = v

        for name, v in zip(keys, (grad / (weight + 16))[:, None] * masks[:, q], strict=True):
            add(name, v)
        left, right = (keys.index(k) for k in ("teen_focus", "young_major"))
        for r in (8, 16, 32):
            coef = grad / (weight + r)
            add("combined" + str(r), coef[left] * masks[left, q] + coef[right] * masks[right, q])
        gap = np.zeros(len(ids))
        gap[ix] = odds(b) - odds(p)
        for name, scope in dict(
            all=cell < 4,
            earth=cell < 2,
            young=cases["young_all"],
            teen=cases["teen_all"],
            target=cases["teen_focus"] | cases["young_major"],
        ).items():
            add("bracket_" + name, 0.5 * gap[q] * scope[q])
    return offsets, inner, raw


def permutation(x, y, cell, design, inner, refs):
    # Shuffle the age-group indicator within each stratum only. Keep the
    # original ages for the teacher, which is held fixed throughout.
    n = len(y)
    _, teen, young, focus, major = design
    use = np.flatnonzero((teen | young)[:n])
    inverse = np.full(len(cell), -1)
    inverse[use] = np.arange(len(use))
    strata = (100 * cell + 10 * np.minimum(4, x.BookingSize.to_numpy()) + major)[use]
    rng = np.random.default_rng(20261215)
    output = {"mixed": [], "aligned": []}
    for j in range(10):
        u = np.tile(teen[use], (100, 1))
        for level in np.unique(strata):
            r = np.flatnonzero(strata == level)
            u[:, r] = rng.permuted(u[:, r], axis=1)
        if j == 0:
            u[0] = teen[use]
        d = {}
        for key in ("fresh", "alt"):
            delta = d[key] = np.zeros(u.shape)
            for t, q, p in inner[key]:
                ask = inverse[q]
                ask = ask[ask >= 0]
                loc = inverse[t]
                active = loc >= 0
                res = y[t][active] - p[active]
                w = p[active] * (1 - p[active])
                for gate in (u & focus[use], ~u & major[use]):
                    z = gate[:, loc[active]].astype(float)
                    beta = (z @ res) / (16 + z @ w)
                    delta[:, ask] += beta[:, None] * gate[:, ask]
        for name, shift in dict(aligned=d["fresh"], mixed=(d["fresh"] + d["alt"]) / 2).items():
            eta = odds(refs[name][use])
            new = eta + shift
            sign = np.where(y[use], -1, 1)
            diff = ((new >= 0) == y[use]).sum(1) - ((eta >= 0) == y[use]).sum()
            ll = np.logaddexp(0, sign * eta).sum() - np.logaddexp(0, sign * new).sum(1)
            output[name].append(np.c_[diff, np.round(ll, 3)])
    return {k: np.vstack(v) for k, v in output.items()}


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    with np.load(CACHE / "age_band.npz") as z, np.load(ART / "local_d14/reference.npz") as h:
        for k, v in dict(ids=ids, y=y, group=g).items():
            for u in (z, h):
                np.testing.assert_array_equal(u[k], v)
        p, a, old = z["chosen"], z["aligned"], h["primary"]
    with np.load(CACHE / "predictions.npz") as z, np.load(CACHE / "aligned.npz") as a0:
        for k, v in dict(ids=ids, group=g, y=y).items():
            for source in (z, a0):
                np.testing.assert_array_equal(source[k], v)
        missed = z["common_wrong"]
        folds = a0["folds"]
    assert missed.shape == (n,) and missed.sum() == 935
    i, truth, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(i, ids)
    np.testing.assert_array_equal(truth, y)
    alt = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(alt[:n]), known)
    refs = dict(mixed=p, aligned=a, legacy=old, alternate=alt)
    design = populations(x, cell)
    cases = design[0]
    offsets, inner, raw = panels(x, y, g, ids, cell, cases)
    report = dict(
        protocol="The pooled passenger counts jump at 18 and drop at 25. Compare a three-level Age replacement in the original ranked Causilo payer contexts with two logit shifts estimated by three inner CatBoost folds. Teen focus: ages 13 to 17, Earth deck F or Mars payers. Young major: ages 18 to 24 with at least 95% of observed spending in food and shopping, or in room service, spa and VR combined. Separate single Newton steps with penalty 16.",
        limits="Exploratory post-selection on reused records. Legacy panel has calibration exposure and omits 161. The age randomization changes only the bracket indicators within payer cell, booking size (4 or more pooled) and concentration. Numeric ages are unchanged for the base and teacher. This diagnostic does not account for the choice of groups, cutoffs or other attempts.",
        columns=["net", "log_gain"],
        screen={},
        results={},
        targets={},
        bracket_replacement=raw,
        roster_age_counts_from_13_to_26=np.bincount(x.Age.fillna(80).to_numpy(int)[cell < 4])[13:27].tolist(),
    )
    output = {}
    for name, full in offsets["full"].items():
        f, u, h = [offsets[k][name][:n] for k in ("fresh", "alt", "fold")]
        ds = dict(mixed=(f + u) / 2, aligned=f, legacy=h, alternate=u)
        rows = {}
        for k, b in refs.items():
            valid = np.isfinite(b[:n])
            d = ds[k]
            np.testing.assert_array_equal(np.isfinite(d), valid)
            score = compare(y, b, d, np.flatnonzero(valid))
            rows[k] = [score["net"], score["log_gain"]]
            if name == "combined16":
                score["orders"] = paired(g, y, b[:n], d)
                if k in ("mixed", "aligned"):
                    output[k] = expit(odds(b) + np.r_[d, full[n:]])
                    score.update(stats(y, g, b, output[k]))
                    score["by_four_fold"] = [
                        compare(y, b, d, np.flatnonzero(folds == j))["net"] for j in range(4)
                    ]
                    assert sum(score["by_four_fold"]) == score["net"]
                    before = (b[:n] >= 0.5) == y
                    after = (output[k][:n] >= 0.5) == y
                    score["original_45_all_wrong"] = dict(
                        corrected_before=int(np.sum(missed & before)),
                        corrected_after=int(np.sum(missed & after)),
                        fixed_by_this_change=int(np.sum(missed & ~before & after)),
                        lost_by_this_change=int(np.sum(missed & before & ~after)),
                    )
                if k != "alternate":
                    score["test_changes"] = int(np.sum((odds(b[n:]) + full[n:] >= 0) != (b[n:] >= 0.5)))
                report["results"][k] = score
        report["screen"][name] = rows
        if name.startswith(("bracket", "combined")) or name in ("teen_focus", "young_major"):
            print(name, list(rows.values()), flush=True)
    for name in ("teen_focus", "young_major"):
        mask = cases[name]
        test = offsets["full"][name][n:][mask[n:]]
        np.testing.assert_array_equal(test, test[0])
        report["targets"][name] = dict(
            train=int(mask[:n].sum()), test=len(test), full_coefficient=float(test[0])
        )
    perm = permutation(x, y, cell, design, inner, refs)
    for name, v in perm.items():
        np.testing.assert_allclose(v[0], report["screen"]["combined16"][name], atol=1e-9)
    ge = np.logical_and.reduce([v[1:] >= v[0] for v in perm.values()])
    report["conditional_reassignment"] = dict(
        draws=len(ge), seed=20261215, at_least_observed_in_both=ge.sum(0).tolist()
    )
    print(report["results"], report["conditional_reassignment"], report["targets"])
    np.testing.assert_allclose(output["mixed"][n:], output["aligned"][n:], rtol=0, atol=1e-12)
    if all(report["results"][k]["net"] > 0 and report["results"][k]["log_gain"] > 0 for k in output):
        report["test"] = export("payer_age", ids[n:], output["mixed"][n:], old[n:] >= 0.5)
        print(report["test"])
        np.savez_compressed(
            CACHE / "payer_age.npz", ids=ids, y=y, group=g, chosen=output["mixed"], aligned=output["aligned"]
        )
    (REPORT / "payer_age.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
