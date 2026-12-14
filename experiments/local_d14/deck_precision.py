"""Isolate the extra evidence in same-deck prices after adjusting for rounded amounts."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap

ARMS = ("deck_precision", "precision", "deck", "same_only", "direct", "previous")
PEAK = 124.963
OFFSETS = np.r_[-32:0, 1:33]


def counts(g, z, w, deck, d):
    u, v, _ = ap.neighbors(g, z, w, d)
    same = (deck[u] == deck[v]) & (deck[u] != "?")
    s = 0.85 * np.hypot(w[u], w[v])
    residual = (z[v] - z[u] - d) / s
    density = np.exp(-0.5 * residual**2) * 0.15 / s
    density[np.abs(residual) > 6] = 0

    def scatter(a):
        return np.bincount(u, weights=a, minlength=len(g))

    full = scatter(density)
    within = scatter(density * same)
    return np.stack([full + 2 * within, full, within])


def fields(g, z, w, deck, d, center):
    low, same, high = np.log1p([counts(g, z, w, deck, -d), center, counts(g, z, w, deck, d)])
    return np.stack([low - same, low - high], axis=-1)


def design(x, g):
    h, i, L, w, a, r, service = next(v for v in ap.inputs(x, g) if v[0] == 2)
    z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
    deck = x.Deck.fillna("?").to_numpy()[i]
    args = (g[i], z, w, deck)
    center = counts(*args, 0)
    main, precision, within = fields(*args, PEAK, center)
    old = ap.fields(g[i], z, w, ap.PEAK[h], a, r)[0]
    masses = []
    diagnostic = {}
    for d in [-135, -130, -125, -120, -115, 0, 125]:
        u, v, k = ap.neighbors(g[i], z, w, d)
        ok = (deck[u] != "?") & (deck[v] != "?")
        same = ok & (deck[u] == deck[v])
        diagnostic[str(d)] = [round(float(k[ok].sum()), 4), round(float(k[same].sum()), 4)]
        if d in (-125, 0, 125):
            masses.append(np.bincount(u, weights=k * (1 + 2 * same), minlength=len(i)))
    lo, mid, hi = np.log1p(masses)
    weighted = np.c_[lo - mid, lo - hi]
    null = [fields(*args, PEAK + offset, center)[0] for offset in OFFSETS]
    design = np.zeros((5 + len(null), len(g), 2))
    design[:, i] = np.stack([main, precision, weighted, within, *null, old])
    code = np.full(len(g), -1, int)
    code[i] = 4 + service
    return code, design, diagnostic


def run():
    x, y, g, ids = ap.booking3.load_manifest()
    code, Z, diag = design(x, g)
    parts = []
    control = []
    for key in ap.late_transfer.PANELS:
        p, v = ap.panel(key, x, y, g, ids, code, Z)
        # aligned_prices.correction appends the first design without projection.
        # Unprojected old input is obtained by passing it as first and last.
        _, old = ap.panel(key, x, y, g, ids, code, Z[[-1, -1]])
        np.testing.assert_array_equal(
            v[:, code[: len(y)] < 0],
            np.broadcast_to(p[code[: len(y)] < 0], (len(v), (code[: len(y)] < 0).sum())),
        )
        values = np.vstack([v[:4], v[-1], old[-1]])
        parts.append((p, values))
        net = ((v >= 0.5) == y).sum(1) - ((p >= 0.5) == y).sum()
        ll = np.log(np.where(y, v / p, (1 - v) / (1 - p))).sum(1)
        control.append(np.c_[net, ll][:-1])
        print(key, net[0], round(ll[0], 4), flush=True)
    result, ok = ap.sleep_propensity.assess(y, g, parts, ARMS)
    scores = np.mean(control, axis=0)
    null = scores[4:]
    tails = (1 + (null >= scores[0]).sum(0)) / (1 + len(null))
    print("offset p", tails)
    d = dict(
        protocol="bbc3604b",
        panels=ap.late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        train=int((code[: len(y)] >= 0).sum()),
        test=int((code[len(y) :] >= 0).sum()),
        weighted_pairs_all_and_same_deck=diag,
        results=result,
        controls=dict(
            order=["net", "log_gain"],
            upper_tail=tails.tolist(),
            offset_mean_gain=np.c_[OFFSETS, null].round(4).tolist(),
        ),
        advance=bool(ok and (tails <= 0.05).all()),
        limits="Exploratory development splits. Offsets assess specificity within the selected price family.",
    )
    (ap.REPORT / "deck_precision.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
