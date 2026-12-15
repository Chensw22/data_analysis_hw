"""Transfer uniform smoothed price density through complete and incomplete two-state bills."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_transfer as ct, fare_transfer as ft, track_density as td
from experiments.local_d15.full_roster import cv, sc, lin, ss, tw

PROTOCOL = "2669c278"
NAMES = ("uniform", "earth", "mars", "midpoint")


def market(L, u, r, deck, ref):
    fields = td.fields(L, u, r, deck)
    s, z, dist, _, _ = fields
    prior = np.bincount(z) / len(z)
    obs = (1 - ref["error"]) * np.eye(3)[z] + ref["error"] * prior[z, None]
    p = expit(u + ref["bias"] + ref["scale"] * r)[s]
    ll, post = td.rr.dp.track(prior, obs, np.exp(-dist[1] / ref["width"]), 1 - p, p)
    np.testing.assert_allclose(ll, ref["ll"], rtol=0, atol=1e-7)
    cfg, ctx = td.ds.fit(fields, td.NAMES.index("uniform"), np.zeros(len(z), bool))
    a = expit(u + cfg["offset"] + cfg["slope"] * r)[s]
    score, b, _ = td.ds.integrate(*ctx, 1 - a, a)
    np.testing.assert_allclose(score, cfg["ll"], rtol=0, atol=1e-8)
    return s, np.array([p, post]), np.array([a, b]), cfg


def variants(g, pay, arrays):
    A, B, R, S, Z, V = arrays
    config = json.loads((td.rr.dp.REPORT / "deck_calibration.json").read_text())["settings"]
    old = np.array([Z[:, -2] / 0.3, V])
    scores = np.full((4, 2, len(pay)), np.nan)
    settings = {}
    for h, idx, groups, _, L, _, u, r, deck in td.rr.visible():
        cv.equal(groups, g[idx])
        s, base, new, cfg = market(L, u, r, deck, config[h])
        j = np.searchsorted(pay, idx[s])
        cv.equal(pay[j], idx[s])
        np.testing.assert_allclose(expit(old[:, j]), base.clip(1e-6, 1 - 1e-6), rtol=0, atol=1e-10)
        updated = logit(new.clip(1e-6, 1 - 1e-6))
        for k, fraction in enumerate((1, 1 - h, h, 0.5)):
            scores[k][:, j] = old[:, j] * (1 - fraction) + updated * fraction
        moved = abs(new - base)
        name = td.rr.dp.ps.ap.HOME[h]
        settings[name] = dict(
            fit=cfg,
            n=len(j),
            mean_change=moved.mean(1).round(6).tolist(),
            over_01=(moved > 0.1).sum(1).tolist(),
        )
        print(name, settings[name], flush=True)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores[1] + scores[2], scores[0] + old, atol=1e-11, rtol=0)
    return [(A, B, R, S, np.c_[Z[:, :-2], 0.3 * p, 0.3 * (z - p)], z) for p, z in scores], settings


def assess(args, pay, options, f, ref):
    x, y, g, ids = args
    count = int(f.max() + 1)
    if count == 6:
        shift, bill = ss.extras(*args, f)
        with np.load(cv.OUT / "replay.npz") as z:
            origin = ss.assemble(z, z["bases"][1], z["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            origin, bill = z["neighbors"], z["bill_estimate"]
    i = np.flatnonzero(np.isfinite(bill))
    assert len(i) == 3568
    refit = ft.update_bill(x, y, g, f, pay, options[0])
    np.testing.assert_allclose(refit, bill, rtol=0, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(0.75 * origin[i] + 0.25 * bill[i], ref[i], rtol=0, atol=1e-10)
    new = np.stack([ft.update_bill(x, y, g, f, pay, arrays)[i] for arrays in options[1:]])
    result = np.tile(ref, (len(new), 1))
    result[:, i] = 0.75 * origin[i] + 0.25 * new
    assert np.isfinite(result).all()
    print(count, ((result >= 0.5) == y).sum(1), flush=True)
    return (ref, result), (bill[i], new), i


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    options, details = variants(g, pay, arrays)
    out = [
        assess(args, pay, [arrays, *options], f % m, ref) for m, ref in zip([6, 12], final[1:], strict=True)
    ]
    cv.equal(out[0][2], out[1][2])
    i = out[0][2]
    stats, ok = ct.summarize(y, g, final, [s[0] for s in out], np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], [s[1] for s in out], NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        track_protocol=td.PROTOCOL,
        tracks=details,
        order=["prior", "posterior"],
        native=native,
        stats=stats,
        advance=ok,
        limits="Uniform smoothing selected with visible deck observations. The two transport partitions reuse outcomes.",
    )
    (cv.REPORT / "density_transfer.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
