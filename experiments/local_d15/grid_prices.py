"""Estimate latent ticket prices shared by many rounded observations, using visible fields only."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_fares as jf
from experiments.local_d14.roster_contrasts import sha256

pp, pt, ap = jf.pp, jf.pt, jf.ap
PROTOCOL = "d4768ba8"
CACHED = jf.ROOT / "artifacts/local_d15" / PROTOCOL / "ratio.npz"
NAMES = ("reference", "grid", "grid_only", "bills", "catalogue", "initial", "fine")


def basis(z, scale, peak, step, *, smooth=False):
    # The same fixed support applies to every fold. No price range is learned from held bills.
    grid = np.arange(4000 / step, 11000 / step + 1) * step

    def row(x):
        start = np.searchsorted(grid, x - 8 * scale - step / 2)
        end = np.searchsorted(grid, x + 8 * scale + step / 2, side="right")
        assert (start > 0).all() and (end < len(grid)).all()
        ptr = np.r_[0, np.cumsum(end - start)]
        i = np.repeat(np.arange(len(z)), end - start)
        j = np.arange(ptr[-1]) + (start - ptr[:-1])[i]
        d = x[i] - grid[j]
        if smooth:
            # Seed masses integrate the full cell, including for errors smaller than the grid spacing.
            lo = (j + 4000 / step - 0.5) * step
            hi = (j + 4000 / step + 0.5) * step
            val = (ndtr((hi - x[i]) / scale[i]) - ndtr((lo - x[i]) / scale[i])) / step
        else:
            val = np.exp(-0.5 * (d / scale[i]) ** 2) / (scale[i] * np.sqrt(2 * np.pi))
        mat = csr_matrix((val, j, ptr), shape=(len(z), len(grid)))
        np.testing.assert_allclose(np.asarray(mat.sum(1)).ravel() * step, 1, rtol=0, atol=2e-11)
        return mat

    return row(z), row(z - peak)


def learn(z, train, peak, rate, seed, obs, *, return_mass=False):
    # Each training observation initially spreads its mass over the uncertainty of its measured price.
    a, b = (m[train] for m in seed)
    mass = (1 - rate) * np.asarray(a.sum(0)).ravel() + rate * np.asarray(b.sum(0)).ravel()
    active = mass > 0
    mass = mass[active] / mass.sum()
    pair = [m[:, active].tocsr() for m in obs]
    unpriced = z[None, :] - np.array([[0], [peak]])
    broad = np.exp(-0.5 * ((unpriced - z[train].mean()) / 700) ** 2) / (np.sqrt(2 * np.pi) * 700)
    base = (1 - rate) * broad[0, train] + rate * broad[1, train]
    fit = ((1 - rate) * pair[0][train] + rate * pair[1][train]).tocsr()
    assert fit.shape == (int(train.sum()), len(mass))

    def held():
        return 0.95 * np.stack([m[~train] @ mass for m in pair]) + 0.05 * broad[:, ~train]

    initial = held()
    ll = []
    for j in range(81):
        density = 0.05 * base + 0.95 * (fit @ mass)
        ll.append(float(np.log(density).sum()))
        if j == 80:
            break
        mass *= fit.T @ (1 / density)
        mass /= mass.sum()
    assert np.diff(ll).min() >= -1e-8
    if return_mass:
        return mass, active
    return (
        held(),
        initial,
        dict(
            active=int(active.sum()),
            effective=float(1 / (mass @ mass)),
            fit_gain=round(ll[-1] - ll[0], 5),
            last=round(ll[-1] - ll[-2], 7),
        ),
    )


def planet(h, groups, z, w, f, table):
    peak = ap.PEAK[h]
    support, prior = pt.catalog(h, table, "paired")
    K = pt.densities(z, np.hypot(w, 0.15), peak, support, prior)
    bank = pp.kernels(groups, z, w, peak)
    views = [
        (basis(z, w, peak, step, smooth=True), basis(z, np.hypot(w, 0.15), peak, step))
        for step in (0.1, 0.05)
    ]
    outcome = np.empty((len(NAMES), len(z)))
    ratios = np.empty((2, len(z)))
    diagnostics = []
    for k in range(4):
        t = f != k
        q = ~t
        assert not np.intersect1d(groups[t], groups[q]).size
        theta, mix = pt.fit(K, prior, np.flatnonzero(t))
        tab = np.stack([m @ theta for m in K])
        ref, peer = [pp.densities(groups, z, peak, bank, tab, mix, t, s)[:, q] for s in (0.5, 1.0)]
        grid, initial, record = learn(z, t, peak, mix, *views[0])
        fine = learn(z, t, peak, mix, *views[1])[0]
        cat = tab[:, q]
        views_out = np.stack([ref, (grid + cat) / 2, grid, peer, cat, (initial + cat) / 2, (fine + cat) / 2])
        assert np.isfinite(views_out).all() and views_out.min() > 0
        outcome[:, q] = np.log((1 - mix) * views_out[:, 0] + mix * views_out[:, 1])
        ratios[:, q] = np.log(views_out[:2, 1] / views_out[:2, 0])
        record.update(
            rows=int(q.sum()), mix=float(mix), max_fine_diff=float(abs(outcome[1, q] - outcome[-1, q]).max())
        )
        diagnostics.append(record)
    return outcome, ratios, diagnostics


def run():
    frame, g, ids = jf.roster()
    table = pt.port_lattice.counts()
    old = json.loads((pt.REPORT / "peer_prices.json").read_text())["by_fold_log_density"]
    orders, lookup = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[lookup]
    combined = np.zeros((len(NAMES), 4))
    ratios = np.full((2, len(g)), np.nan)
    details = {}
    for h, i, L, w, a, r, _ in ap.inputs(frame, g):
        home = ap.HOME[h]
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        scores, ratios[:, i], checks = planet(h, g[i], z, w, fold[i], table)
        ll = np.stack([scores[:, fold[i] == k].sum(1) for k in range(4)], axis=1)
        np.testing.assert_allclose(ll[[0, 3, 4]], [old[home][s] for s in pp.SOURCES], rtol=0, atol=0.000051)
        gain = ll - ll[0]
        details[home] = dict(
            n=len(i),
            reference=ll[0].round(5).tolist(),
            gain=gain.round(6).tolist(),
            total=gain.sum(1).round(6).tolist(),
            folds=checks,
        )
        combined += gain
        print(home, gain.sum(1).round(5), flush=True)
    assert (np.isfinite(ratios).sum(1) == 6456).all()
    total = combined.sum(1)
    valid = bool(total[1] > 0 and total[1] > details["Europa"]["total"][1])
    report = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        details=details,
        totals=total.round(6).tolist(),
        by_fold=combined.round(6).tolist(),
        pass_density=valid,
        limits="Scores are for held-out rounded charges, not labels. Registration offsets and peak shifts were previously developed on these public fields.",
    )
    if valid:
        CACHED.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHED, ids=ids, groups=g, fold=fold, ratios=ratios)
        report["sha256"] = sha256(CACHED)
    print(total.round(4), valid, flush=True)
    (jf.REPORT / "grid_prices.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
