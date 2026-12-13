"""Fit starboard exposure with a center that moves through successive decks.

Compare a slanted band across decks, a fixed center, an implausible deck
order and independent peaks. Passenger offsets exclude location within a
deck, side and booking number. All estimates are development diagnostics.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.solo_zones_d14.affinity import inputs, fit_offsets
from experiments.earth_d14.worker import ART, FEES, TAGS, load_manifest, split

OUT = ART / "pulse_d14"


def training():
    OUT.mkdir(exist_ok=True)
    x, y, g, ids = load_manifest()
    fields, _ = inputs(x, g)
    for tag in sorted(TAGS, key=lambda k: not k.startswith("fresh")):
        file = OUT / f"{tag}.npz"
        if file.exists():
            continue
        t, q = split(tag)
        assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
        offset = fit_offsets(fields, g, y, t, q)
        assert len(offset) == len(t) + len(q) and np.isfinite(offset).all()
        np.savez_compressed(file, t=t, q=q, labels=y[t], ids=ids[q], eta=offset)
        print(tag, len(t), len(q), flush=True)


DECKS = "ABCDEFG"
MODES = ("none", "flat", "slant", "shuffle", "free", "people", "absolute")


def design(x, g):
    # Physical coordinates use the observed passenger manifest only.
    deck = x.Deck.fillna("?").to_numpy(str)
    height = np.where(deck[:, None] == np.array(list(DECKS)), 1.0, 0.0)
    active = x.Side.eq("S").fillna(False).to_numpy(bool) & np.isin(deck, list(DECKS))
    lanes = x.Deck + x.Side
    u = x.CabinNumber
    phase = (u / u.groupby(lanes).transform("max")).fillna(0.5).to_numpy()
    occupied = (u.groupby(lanes).rank(method="average", pct=True)).fillna(0.5).to_numpy()
    absolute = u.fillna(900).to_numpy() / 1800
    paid = x[FEES].gt(0).any(axis=1).to_numpy()
    _, traits = inputs(x, g)
    group = height * (paid[:, None] - 0.5)
    intercept = np.c_[
        traits * 0.6, height * 0.36, group * 0.52, active[:, None] * np.c_[0.45 * height, 0.55 * group]
    ]
    response = np.c_[traits * 1.35, 1.2 * height, 1.45 * group]
    return deck, active, intercept, response, height, dict(people=occupied, absolute=absolute, normal=phase)


def geometry(m, mode):
    # Columns determine the location of the peak and the log bandwidth.
    ones = np.ones((len(m), 1))
    if mode == "free":
        return 0.17 * m, 0.45 * m
    if mode == "flat":
        return 0.15 * ones, 0.45 * ones
    order = np.arange(7) if mode != "shuffle" else np.array([4, 0, 6, 3, 1, 5, 2])
    z = (m @ (order - 3))[:, None]
    return np.c_[0.15 * ones, 0.045 * z], 0.45 * ones


def fit(s, t, q, yt, offset, mode):
    _, active, w, z, height, coords = s
    i = np.r_[t, q]
    n = len(t)
    b = np.c_[w[i], 0.16 * offset]
    a = z[i] * active[i, None]
    pos = coords.get(mode, coords["normal"])[i]
    loc, scale = geometry(height[i], mode)
    cuts = np.cumsum([b.shape[1], a.shape[1], loc.shape[1]])
    if mode == "none":
        a.fill(0)

    def forward(theta, idx):
        beta, amp, c, k = np.split(theta, cuts)
        center = 0.5 + loc[idx] @ c
        width = 0.14 * np.exp(scale[idx] @ k)
        gap = (pos[idx] - center) / width
        p = np.exp(-0.5 * gap * gap)
        signal = a[idx] @ amp
        eta = offset[idx] + b[idx] @ beta + p * signal
        return eta, center, width, gap, p, signal

    def loss(theta):
        eta, _, width, gap, p, signal = forward(theta, slice(n))
        r = expit(eta) - yt
        h = r * p * signal * gap
        grad = np.r_[b[:n].T @ r, a[:n].T @ (r * p), loc[:n].T @ (h / width), scale[:n].T @ (h * gap)]
        return 0.5 * theta @ theta + np.sum(np.logaddexp(0, eta) - yt * eta), theta + grad

    initial = np.zeros(cuts[-1] + scale.shape[1])
    res = minimize(loss, initial, method="L-BFGS-B", jac=True, options=dict(maxiter=450, ftol=1e-10))
    if not res.success:
        raise ValueError((mode, res.message))
    eta = forward(res.x, slice(n, None))[0]
    c, k = np.split(res.x, cuts)[-2:]
    center, width = geometry(np.eye(7), mode)
    return eta, 0.5 + center @ c, 0.14 * np.exp(width @ k)


def prediction(tag, design, y, g, ids):
    t, q = split(tag)
    assert not np.intersect1d(g[t], g[q]).size
    with np.load(OUT / f"{tag}.npz") as z:
        for name, v in dict(t=t, q=q, ids=ids[q], labels=y[t]).items():
            np.testing.assert_array_equal(z[name], v)
        offset = z["eta"]
    score = {}
    centers, widths = [], []
    for mode in MODES:
        p, c, w = fit(design, t, q, y[t], offset, mode)
        score[mode] = p
        centers.append(c)
        widths.append(w)
    np.savez_compressed(
        OUT / f"fitted_{tag}.npz",
        ids=ids[q],
        t=t,
        q=q,
        labels=y[t],
        teacher=offset[len(t) :],
        centers=centers,
        widths=widths,
        modes=MODES,
        **score,
    )
    print(tag, len(q), np.round(centers[2], 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        training()
        x, y, g, ids = load_manifest()
        s = design(x, g)
        for tag in sorted(TAGS, key=lambda k: 0 if k == "full" else (1 if k.startswith("fresh") else 2)):
            prediction(tag, s, y, g, ids)
