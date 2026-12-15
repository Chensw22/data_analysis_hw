"""Cross two price spacings with a fast/slow reversible process on each deck track."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import adjacent_covariance as ac, density_transfer as dt
from experiments.local_d15.density_transfer import cv, ct, sc, lin, td

PROTOCOL = "96487050"
RATIOS = (1, 10)
NAMES = ("smoothed_dual", "smoothed", "raw_dual")
ALL = (*NAMES, "raw")


def transition(prior, normalized_gap, ratio):
    """P[i,j] from state i to state j. States are (fast,slow) x three decks.

    At a refresh choose a new deck from prior, and a new rate in proportion to
    the rates a,b. Thus the time-stationary probability of each phase is 1/2.
    With a+b=2 the mean refresh rate is 1 in units of the reference width.
    The effective phase change rate in either direction is a*b/2.
    """
    t = np.asarray(normalized_gap)[:, None, None]
    a, b = 2 * ratio / (ratio + 1), 2 / (ratio + 1)
    no_fast, no_slow = np.exp(-a * t), np.exp(-b * t)
    same_phase = (1 + np.exp(-a * b * t)) / 2
    fast = no_fast * np.eye(3) + (same_phase - no_fast) * prior
    slow = no_slow * np.eye(3) + (same_phase - no_slow) * prior
    flip = np.broadcast_to((1 - same_phase) * prior, fast.shape)
    return np.block([[fast, flip], [flip, slow]])


def scan(low, high, emission, pi):
    state = np.outer(pi, pi)
    ans = np.empty_like(emission)
    ll = 0.0
    for j, step in enumerate(low):
        state = step.T @ state @ high[j]
        ans[j] = state
        state *= emission[j]
        mass = state.sum()
        ll += np.log(mass)
        state /= mass
    return ans, ll


def verify():
    from scipy.linalg import expm

    prior = np.array([0.13, 0.51, 0.36])
    pi = np.tile(prior, 2) / 2
    delta = np.array([0.0, 1e-6, 0.02, 0.2, 0.22, 1.0, 7.0, 80.0])
    max_error = 0.0
    for c in RATIOS:
        T = transition(prior, delta, c)
        rates = 2 * np.repeat([c, 1.0], 3) / (c + 1)
        redraw = prior.tolist() * 2
        Q = rates[:, None] * (rates * redraw / 2 - np.eye(6))
        truth = np.stack([expm(Q * d) for d in delta])
        err = np.max(abs(T - truth))
        assert err < 2e-12 and T.min() >= -1e-15
        np.testing.assert_allclose(T.sum(2), 1.0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(pi @ T - pi, 0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(T * pi[:, None], (T * pi[:, None]).transpose(0, 2, 1), atol=1e-13)
        np.testing.assert_allclose(T[2] @ T[3], T[4], rtol=0, atol=1e-13)
        max_error = max(max_error, float(err))
    return max_error


def infer(prior, cfg, gap, mix, obs, ratio):
    width = np.broadcast_to(cfg["width"], (2,))
    low, high = [transition(prior, gap / d, ratio) for d in width]
    pi = np.tile(prior, 2) / 2
    w = mix[:, None, None]
    emission = (1 - w) * obs[:, :, None] + w * obs[:, None, :]
    full = np.tile(emission, (1, 2, 2))
    left, ll = scan(low, high, full, pi)
    right, backward = scan(np.r_[low[:1], low[:0:-1]], np.r_[high[:1], high[:0:-1]], full[::-1], pi)
    np.testing.assert_allclose(ll, backward, rtol=0, atol=1e-8)
    pair = left * right[::-1] / np.outer(pi, pi)
    pair /= pair.sum((1, 2), keepdims=True)
    pair = pair.reshape(len(w), 2, 3, 2, 3).sum((1, 3))
    post = (w * pair * obs[:, None, :]).sum((1, 2)) / (pair * emission).sum((1, 2))
    prob = (1 - w[:, 0]) * pair.sum(2) + w[:, 0] * pair.sum(1)
    prob = cfg["error"] * prior + (1 - cfg["error"]) * prob
    np.testing.assert_allclose(prob.sum(1), 1, rtol=0, atol=1e-12)
    assert (prob > 0).all() and (post >= -1.0e-12).all() and (post <= 1 + 1.0e-12).all()
    return prob, post


def estimates(bank, mask, reference=None):
    keys, deck, spaces, u, r = bank
    shown = np.where(mask, 0, deck)
    prior = np.bincount(shown[~mask], minlength=3) / (~mask).sum()
    predictions = np.empty((4, len(keys), 3))
    states = np.empty((4, 2, len(keys)))
    for index, variant in enumerate((3, 1)):
        if variant == 1 and reference is not None:
            assert not mask.any()
            # The incumbent used a different numerical optimizer on the full visible roster.
            cfg = dict(
                offset=reference["bias"],
                slope=reference["scale"],
                width=reference["width"],
                error=reference["error"],
            )
            pars = np.array([cfg["offset"], cfg["slope"], logit(cfg["error"]), np.log(cfg["width"])])
            control = td.ds.context(pars, prior, shown, spaces[variant], mask)
        else:
            cfg, control = td.ds.fit((keys, shown, spaces, u, r), variant, mask)
        obs = (1 - cfg["error"]) * np.eye(3)[shown] + cfg["error"] * prior[shown, None]
        obs[mask] = 1.0
        gap = np.r_[0.0, spaces[variant][1:]]
        mix = expit(u + cfg["offset"] + cfg["slope"] * r)
        for c in RATIOS:
            p, q = infer(prior, cfg, gap, mix, obs, c)
            if c == 1:
                if mask.any():
                    np.testing.assert_allclose(p[mask], control, rtol=0, atol=1e-10)
                else:
                    baseline = td.ds.integrate(*control, 1 - mix, mix)[1]
                    np.testing.assert_allclose(q, baseline, rtol=0, atol=1e-10)
            np.testing.assert_allclose(q[mask], mix[mask], rtol=0, atol=1e-11)
            j = 2 * index + int(c == 1)
            predictions[j] = p
            states[j] = [mix, q]
    return predictions, states


def masked():
    panels = {"random": [], "block": []}
    tables = {key: {} for key in panels}
    targets, full = [], []
    prev = json.loads((cv.REPORT / "track_density.json").read_text())["stats"]
    for h, idx, g, f, L, _, u, r, y in td.rr.visible():
        home = td.rr.dp.ps.ap.HOME[h]
        bank = td.fields(L, u, r, y)
        order, deck = bank[:2]
        targets.append(deck)
        for key, fold in (("random", f), ("block", (g // 128) % 5)):
            pred = np.full((4, len(g), 3), np.nan)
            for k in range(5):
                mask = fold[order] == k
                assert not np.intersect1d(g[order[mask]], g[order[~mask]]).size
                pred[:, mask] = estimates(bank, mask)[0][:, mask]
            assert np.isfinite(pred).all()
            panels[key].append(pred)
            info = td.metrics(deck, pred)
            for a, b in ((1, 3), (3, 1)):
                assert info["correct"][a] == prev[key][home]["correct"][b]
                assert abs(info["log_likelihood"][a] - prev[key][home]["log_likelihood"][b]) < 1.0e-4
            tables[key][home] = info
            print(home, key, info["correct"], info["log_gain"], flush=True)
        reference = json.loads((td.rr.dp.REPORT / "deck_calibration.json").read_text())["settings"][h]
        full.append((idx[order], g[order], estimates(bank, np.zeros(len(deck), bool), reference)[1]))
    passed = True
    for key, sets in panels.items():
        s = td.metrics(np.concatenate(targets), np.concatenate(sets, axis=1))
        tables[key]["all"] = s
        passed &= s["correct"][0] > s["correct"][1] and s["log_gain"][0] > 0
        print(key, s, flush=True)
    return tables, full, passed


def run():
    error = verify()
    tables, full, aux = masked()
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    A, B, R, S, Z, V = arrays
    scores = np.full((4, 2, len(pay)), np.nan)
    for idx, groups, states in full:
        where = np.searchsorted(pay, idx)
        cv.equal(pay[where], idx)
        cv.equal(g[idx], groups)
        scores[:, :, where] = states
    assert np.isfinite(scores).all()
    base = expit(np.vstack([Z[:, -2] / 0.3, V]))
    gap = float(np.max(abs(base - scores[-1].clip(1.0e-6, 1 - 1.0e-6))))
    print("Original posterior discrepancy", gap, flush=True)
    assert gap < 1.0e-10
    options = [arrays]
    for a, b in logit(scores[:-1].clip(1.0e-6, 1 - 1.0e-6)):
        options.append((A, B, R, S, np.c_[Z[:, :-2], 0.3 * a, 0.3 * (b - a)], b))
    out = [dt.assess(args, pay, options, f % m, ref) for m, ref in zip((6, 12), final[1:], strict=True)]
    i = out[0][2]
    cv.equal(i, out[1][2])
    parts = [a[0] for a in out]
    stats, ok = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], [a[1] for a in out], NAMES)
    prior = json.loads((cv.REPORT / "density_transfer.json").read_text())["stats"]["uniform"]
    cv.equal(stats["smoothed"]["net_by_split"], prior["net_by_split"])
    support = ac.unanimous(y, g, ids, f, parts, NAMES)
    a = support[NAMES[0]]
    keep = aux and ok and min(np.subtract(a["repaired"], a["broken"])) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        max_transition_error=error,
        base_drift=gap,
        auxiliary_order=ALL,
        auxiliary_reference="smoothed",
        deck=tables,
        deck_pass=bool(aux),
        native=native,
        stats=stats,
        consensus=support,
        advance=bool(keep),
        limits="Repeated grouped development splits. The unsmoothed speed ratios were explored first.",
    )
    (cv.REPORT / "deck_duration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
