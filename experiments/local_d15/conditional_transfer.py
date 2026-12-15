"""Use conditional deck frequencies to price complete and incomplete bills."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import density_transfer as dt, conditional_decks as cd
from experiments.local_d15.density_transfer import ct, cv, lin, sc

PROTOCOL = "366a5a5c"
NAMES = ("joint", "independent", "same", "earth", "mars")


def infer(pi, obs, w, emit, gap):
    state = cd.evaluate(pi, emit, gap, True).reshape(-1, 3, 3)
    lo = (1 - w) * (state.sum(2) * obs).sum(1)
    hi = w * (state.sum(1) * obs).sum(1)
    np.testing.assert_allclose(lo + hi, (state.reshape(-1, 9) * emit).sum(1), rtol=0, atol=1.0e-11)
    return hi / (lo + hi)


def variants(g, pay, arrays):
    A, B, R, S, Z, V = arrays
    settings = json.loads((cd.rr.dp.REPORT / "deck_calibration.json").read_text())["settings"]
    new = np.tile(V, (len(NAMES), 1))
    details = {}
    used = []
    for h, i, grp, _, L, _, u, r, deck in cd.rr.visible():
        cv.equal(g[i], grp)
        cfg = settings[h]
        order, gap = cd.ordered(L, cfg["width"])
        idx = np.searchsorted(pay, i[order])
        cv.equal(pay[idx], i[order])
        used.append(idx)
        prior = np.bincount(deck) / len(deck)
        base = np.outer(prior, prior).ravel()
        obs = ((1 - cfg["error"]) * np.eye(3)[deck] + cfg["error"] * prior[deck, None])[order]
        w = expit(u + cfg["bias"] + cfg["scale"] * r)[order]
        np.testing.assert_allclose(
            w.clip(1.0e-6, 1.0 - 1.0e-6), expit(Z[idx, -2] / 0.3), atol=1.0e-10, rtol=0
        )
        emit = cd.emission(w, obs)
        np.testing.assert_allclose(cd.evaluate(base, emit, gap), cfg["ll"], rtol=0, atol=1.0e-7)
        models = np.stack([cd.fit(base, cols, emit, gap) for cols in cd.BASES])
        post = np.stack([infer(pi, obs, w, emit, gap) for pi in models])
        clipped = post.clip(1.0e-6, 1.0 - 1.0e-6)
        np.testing.assert_allclose(clipped[1], expit(V[idx]), rtol=0, atol=1.0e-10)
        new[:3, idx] = logit(clipped[[0, 2, 3]])
        new[3 + h, idx] = new[0, idx]
        name = cd.rr.dp.ps.ap.HOME[h]
        moved = abs(post[0] - post[1])
        details[name] = dict(
            n=len(idx),
            mean=float(moved.mean()),
            above_01=int((moved > 0.1).sum()),
            joint=models[0].reshape(3, 3).round(6).tolist(),
            same_deck=(models[:, cd.A == cd.B]).sum(1).round(6).tolist(),
        )
        print(name, details[name], flush=True)
    cv.equal(np.sort(np.concatenate(used)), np.arange(len(pay)))
    np.testing.assert_allclose(new[3] + new[4], new[0] + V, rtol=0, atol=1.0e-12)
    return [arrays, *[(A, B, R, S, np.c_[Z[:, :-1], 0.3 * v - Z[:, -2]], v) for v in new]], details


def run():
    assert json.loads((cv.REPORT / "conditional_decks.json").read_text())["advance"]
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    options, details = variants(g, pay, arrays)
    out = [dt.assess(args, pay, options, f % m, ref) for m, ref in zip([6, 12], final[1:], strict=True)]
    cv.equal(out[0][2], out[1][2])
    i = out[0][2]
    stats, ok = ct.summarize(y, g, final, [s[0] for s in out], np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], [s[1] for s in out], NAMES)
    for rec in native.values():
        rec["net_by_split"] = np.subtract(rec["fixed"], rec["harmed"]).tolist()
    passed = ok and min(native["joint"]["net_by_split"] + native["joint"]["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        deck_order=cd.NAMES,
        tracks=details,
        native=native,
        stats=stats,
        advance=bool(passed),
        limits="The joint distribution was selected using visible deck observations. The two transport panels share labels.",
    )
    (cv.REPORT / "conditional_transfer.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
