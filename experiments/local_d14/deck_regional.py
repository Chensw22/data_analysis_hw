"""Refit fee regions with two booking-visible price probabilities."""

import hashlib
import json
import resource
import sys
import time
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_regional as ar, booking3
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles, sha256

PANELS = (*ar.PANELS, *ar.ADDITIONAL)
PATH = CACHE / "deck_regional_be08545d.npz"
ARMS = ("half", "full", "blend", "flip")


def prepare():
    from experiments.local_d14 import deck_calibration as dc

    x, y, g, ids = booking3.load_manifest()
    z, params = dc.signals(x, g)
    prior = json.loads((REPORT / "deck_calibration.json").read_text())
    assert params == prior["settings"]
    columns = z[[1, 0]].T + np.sqrt(0.1)
    columns[z[0] == 0] = np.nan
    assert np.isfinite(columns[: len(y)]).all(1).sum() == 3200
    if PATH.exists():
        with np.load(PATH) as f:
            ar.equal(ids, f["ids"])
            ar.equal(f["columns"], columns)
    else:
        np.savez_compressed(PATH, ids=ids, columns=columns)
    print("prepared", np.isfinite(columns).all(1).sum())


def source(key, k, y, g, ids, cell, digest):
    n = len(y)
    if key == "test":
        with np.load(ar.OUT / "test.npz") as f:
            for name, v in dict(
                ids=ids, labels=y, digest=digest, seed=441, checkpoint=booking3.WEIGHT
            ).items():
                ar.equal(f[name], v)
            t, q = np.flatnonzero(cell[:n] < 3), np.flatnonzero(cell[n:] < 3) + n
            return t, q, f["scores"][1, q - n]
    spec = ar.specs(key, k, y, g, ids, cell, digest)
    with np.load(ar.OUT / f"{key}{k}.npz") as f:
        for name, v in spec.items():
            ar.equal(f[name], v)
        t, q = spec["t"], spec["q"]
        use = cell[q] < 3
        return t[cell[t] < 3], q[use], f["scores"][1, use]


def batches(y, g, ids, cell, digest):
    for key in (*PANELS, "test"):
        for k in range(4 if key in ("aligned", "block") else 1 if key == "test" else 3):
            t, q, prior = source(key, k, y, g, ids, cell, digest)
            assert not np.intersect1d(g[t], g[q]).size
            signature = hashlib.sha256()
            for a in [t, q, y[t], prior]:
                signature.update(a.tobytes())
            yield key, k, t, q, prior, signature.hexdigest()


def fit():
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    with np.load(PATH) as f:
        packet = dict(f)
    ar.equal(ids, packet["ids"])
    cell = profiles(x, g)[0]
    variants, digest, _ = ar.tables(x, g)
    tab = variants[1].copy()
    tab[["price_prior", "price_posterior"]] = packet["columns"]
    assert tab.shape[1] == 21
    start = time.monotonic()
    for key, k, t, q, _, sig in batches(y, g, ids, cell, digest):
        name = f"{key}{k}"
        if name in packet:
            assert packet[name + "_sig"] == sig
            continue
        p = np.full(len(q), np.nan)
        for c in range(3):
            tr = t[cell[t] == c]
            use = np.flatnonzero(cell[q] == c)
            p[use] = booking3.forecast(tab.iloc[tr], y[tr], tab.iloc[q[use]], 441)[:, 1]
        assert np.all((p > 0) & (p < 1))
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        print(name, len(q), peak, "MiB", round(time.monotonic() - start, 2), "s", flush=True)
        packet[name] = p
        packet[name + "_sig"] = sig
        packet[name + "_peak"] = peak
        temp = PATH.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **packet)
        temp.replace(PATH)


def change(base, old, new, eligible):
    out = np.tile(base, (len(ARMS), 1))
    i = np.flatnonzero(eligible)
    p, a, b = base[i], old[i], new[i]
    delta = logit(b) - logit(a)
    flip = ((p >= 0.5) == (a >= 0.5)) & ((a >= 0.5) != (b >= 0.5))
    out[:, i] = np.stack(
        [expit(logit(p) + 0.5 * delta), expit(logit(p) + delta), 0.75 * p + 0.25 * b, np.where(flip, b, p)]
    )
    return out


def scores(x, y, g, ids):
    n = len(y)
    cell = profiles(x, g)[0]
    _, digest, _ = ar.tables(x, g)
    with np.load(PATH) as f:
        ar.equal(f["ids"], ids)
        valid = np.isfinite(f["columns"]).all(1)
        assert np.all(cell[valid] < 3)
        results = {name: np.full((2, len(ids)), np.nan) for name in (*PANELS, "test")}
        peaks = []
        for key, k, t, q, prior, sig in batches(y, g, ids, cell, digest):
            name = f"{key}{k}"
            assert f[name + "_sig"] == sig
            peaks.append(int(f[name + "_peak"]))
            assert np.isnan(results[key][:, q]).all()
            results[key][:, q] = np.stack([prior, f[name]])
    for key, v in results.items():
        subset = np.arange(len(ids)) >= n if key == "test" else np.arange(len(ids)) < n
        ar.equal(np.isfinite(v).all(0), subset & (cell < 3))
    return results, valid, max(peaks)


def evaluate():
    from experiments.local_d14 import age_transfer as at
    from experiments.local_d14 import upward_prices as up

    x, y, g, ids, base = at.inputs()
    n = len(y)
    results, eligible, peak = scores(x, y, g, ids)
    assert eligible[:n].sum() == 3200 and eligible[n:].sum() == 1598
    i = np.flatnonzero(eligible[:n])
    native, local, proxy = [], [], []
    correct = []
    for key, p in zip(PANELS, base, strict=True):
        old, new = results[key][:, :n]
        native.append((old[i], new[None, i]))
        correct.append([int(((z[i] >= 0.5) == y[i]).sum()) for z in (old, new)])
        before = up.source(key, x, y, g, ids)[1][0]
        for parts, ref in [(local, p), (proxy, before)]:
            parts.append((ref, change(ref, old, new, eligible[:n])))
    score = up.sleep_propensity.assess
    direct, _ = score(y[i], g[i], native, ("posterior",))
    full, ok = score(y, g, local, ARMS)
    matched, _ = score(y, g, proxy, ARMS)
    with np.load(CACHE / "upward_prices.npz") as z:
        ar.equal(ids, z["ids"])
        p0 = z["aligned"][n:]
        for key in PANELS:
            ar.equal(p0, z[key][n:])
    names, best = up.late_stable.scored()
    ar.equal(ids[n:], names)
    old, new = results["test"][:, n:]
    a, b = [change(v, old, new, eligible[n:]) for v in (p0, best)]
    hits = (a >= 0.5) != (p0 >= 0.5)
    kept = (b >= 0.5) != (best >= 0.5)
    common = hits & kept & ((a >= 0.5) == (b >= 0.5))
    test = dict(
        local=hits.sum(1).tolist(),
        scored=kept.sum(1).tolist(),
        both=common.sum(1).tolist(),
        scored_up=(kept & (best < 0.5)).sum(1).tolist(),
        both_ids=names[common[0]].tolist(),
    )
    print(correct, test)
    out = dict(
        protocol="be08545d",
        panels=PANELS,
        arms=ARMS,
        order=["mean", "lower", "upper"],
        train=len(i),
        test_rows=int(eligible[n:].sum()),
        cache=PATH.name,
        sha256=sha256(PATH),
        peak_mib=peak,
        correct=correct,
        native=direct,
        full=full,
        proxy=matched,
        test=test,
        advance=bool(ok and all(direct["posterior"][k][0] > 0 for k in ("net", "log_gain"))),
        limits="Repeated use of development outcomes informed design. The proxy starts from ranked. Only the test reference corresponds to 59849904.",
    )
    (REPORT / "deck_regional.json").write_text(json.dumps(out, indent=2) + "\n")


SWAPS = ("swap", "aligned", "keep_offsets", "remove_only", "half_offsets", "all_weight", "recompute_peer")


def adjustments(x, g):
    from experiments.local_d14 import bill_ratios, ratio_extension as ratio, mars_ratio, food_density

    data = bill_ratios.inputs(x, g)
    fn, keys, _ = food_density.design(x, g)
    return np.vstack(
        [
            mars_ratio.fields(data, peak=ratio.PEAK),
            bill_ratios.design(data)[1],
            ratio.food(x, data),
            0.5 * (ratio.outer_peak(data, 0.5) + ratio.outer_peak(data, 1)),
            fn(np.ones(len(g)))[keys.index("amount_100")],
        ]
    )


def strip(key, x, y, g, ids, z):
    from experiments.local_d14 import age_transfer as at, peer_sleep

    rows, _, _, f = peer_sleep.design(x, g)
    mask = np.zeros(len(g))
    mask[rows] = np.isin(2 * (f[rows, 0] - 2) + f[rows, 3], peer_sleep.PAIR)
    n = len(y)
    delta, scale = np.full((2, len(ids)), np.nan)
    it = (
        at.signed_tariff.latent_price.inner(g, n, ids, "full")
        if key == "test"
        else at.blocks(x, y, g, ids, key)
    )
    for t, q, tr in it:
        assert not np.intersect1d(g[t], g[q]).size
        a = z[:, t]
        beta = a @ (y[t] - tr) / (np.array([8, 8, 16, 16, 16, 16]) + a**2 @ (tr * (1 - tr)))
        delta[q] = beta @ z[:, q]
        w = tr * (1 - tr)
        reg = 4 * w * mask[t]
        scale[q] = mask[q] * (reg @ (y[t] - tr)) / (10 + (reg**2) @ w)
    return np.stack([delta, scale])


def replace(base, inputs, valid, cell, regional, effect):
    _, _, raw, paid, food = inputs
    i = np.flatnonzero(valid)
    original, now = regional[:, i]
    assert np.isfinite(now).all() and np.isfinite(effect[:, i]).all()

    def combine(region):
        mixture = (raw[0][i] + region) * 0.5
        return np.where(cell[i] < 2, (mixture + raw[2][i]) * 0.5, mixture)

    np.testing.assert_allclose(combine(raw[1][i]), paid[i], rtol=0, atol=1.0e-12)
    other = logit(food[i]) - logit(paid[i])
    change, scale = effect[:, i]
    orig = paid[i]
    alt = combine(now)
    peer_delta = 4 * scale * (alt * (1 - alt) - orig * (1 - orig))
    logits = logit(alt) + other
    updated = np.stack(
        [
            logits - change,
            logit(combine(original)) + other - change,
            logits,
            logit(food[i]) - change,
            logits - 0.5 * change,
            logit(now) + other - change,
            logits - change + peer_delta,
        ]
    )
    out = np.tile(base, (len(SWAPS), 1))
    out[:, i] = expit(updated)
    return out


def substitute():
    from experiments.local_d14 import age_transfer as at, upward_prices as up

    x, y, g, ids, base = at.inputs()
    n = len(y)
    old = json.loads((REPORT / "deck_regional.json").read_text())
    assert old["sha256"] == sha256(PATH)
    results, eligible, _ = scores(x, y, g, ids)
    cell = profiles(x, g)[0]
    z = adjustments(x, g)
    parts = []
    counts = []
    for key, p in zip(PANELS, base, strict=True):
        inputs = up.source(key, x, y, g, ids)[1]
        correction = strip(key, x, y, g, ids, z)
        out = replace(p, inputs, eligible[:n], cell[:n], results[key][:, :n], correction[:, :n])
        parts.append((p, out))
        counts.append(((out >= 0.5) == y).sum(1).tolist())
    score = up.sleep_propensity.assess
    full, ok = score(y, g, parts, SWAPS)
    improvement, _ = score(y, g, [(v[1], v[:1]) for _, v in parts], ("vs_aligned",))
    with np.load(CACHE / "upward_prices.npz") as f:
        ar.equal(f["ids"], ids)
        p = f["aligned"][n:]
    inputs = up.source("test", x, y, g, ids)[1]
    correction = strip("test", x, y, g, ids, z)
    test = replace(p, inputs, eligible[n:], cell[n:], results["test"][:, n:], correction[:, n:])
    best = inputs[0]
    info = dict(
        vs_local=((test >= 0.5) != (p >= 0.5)).sum(1).tolist(),
        vs_best=((test >= 0.5) != (best >= 0.5)).sum(1).tolist(),
    )
    summary = dict(
        protocol="01d56a90",
        panels=PANELS,
        arms=SWAPS,
        order=["mean", "lower", "upper"],
        correct=counts,
        full=full,
        test=info,
        **improvement,
        advance=bool(ok and all(improvement["vs_aligned"][k][0] > 0 for k in ("net", "log_gain"))),
        limits="Exploratory decision after examining simple transfer. Price calibrations share inputs. Panels reuse the same labelled passengers.",
    )
    print(counts, info)
    (REPORT / "deck_substitution.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        if "--fit" in sys.argv:
            fit()
        elif "--swap" in sys.argv:
            substitute()
        elif "--prepare" in sys.argv:
            prepare()
        else:
            evaluate()
