"""Distinguish same-query error correlation from a useful transfer of training-order residuals."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3_eval, ordered_response as mix
from experiments.local_d14.roster_contrasts import FEES, REPORT, odds

NAMES = ("main", "tree", "any_deck", "service_only", "shifted", "reverse")


def design(x, g):
    assert "Transported" not in x
    _, source = mix.bill_response.design(x, g)
    a = x[FEES].to_numpy(float)
    deck = x.Deck.fillna("?").to_numpy()
    service = a[:, [0, 3, 4]].sum(1) > a[:, 1:3].sum(1)
    data = {}
    for h in mix.prices.SETTINGS:
        ok, base, basket, ratios = source[h]
        i = np.flatnonzero(ok)
        data[h] = (i, basket, np.c_[base, ratios])

    def kernel(shift, any_deck=False):
        rows = []
        for h, (i, *_) in data.items():
            b, s = mix.prices.amounts(
                a[i], mix.prices.missing_share.ALPHA[3 - mix.prices.SETTINGS[h][0]], True
            )
            o = np.argsort(b)
            q = np.flatnonzero(service[i])
            start = np.searchsorted(b[o], b[q] + shift - 6)
            end = np.searchsorted(b[o], b[q] + shift + 6, side="right")
            count = end - start
            r = np.repeat(q, count)
            j = o[np.arange(len(r)) + np.repeat(end - np.cumsum(count), count)]
            keep = g[i[r]] != g[i[j]]
            if not any_deck:
                keep &= (deck[i[r]] != "?") & (deck[i[r]] == deck[i[j]])
            r, j = r[keep], j[keep]
            w = np.exp(-0.5 * (b[r] + shift - b[j]) ** 2 / (s[r] ** 2 + s[j] ** 2))
            rows.append((i[r], i[j], w))
        a0, b0, w = map(np.concatenate, zip(*rows, strict=True))
        return csr_matrix((w, (a0, b0)), shape=(len(g), len(g)))

    fixed = kernel(0.0)
    return data, [fixed, kernel(0.0, True), fixed.multiply(service[None, :]).tocsr(), kernel(16.0)]


def teacher(data, g, t, labels):
    pred = np.full(len(t), np.nan)
    for a, b in GroupKFold(3, shuffle=True, random_state=20261214).split(t, groups=g[t]):
        assert not np.intersect1d(g[t[a]], g[t[b]]).size
        for i, X, Z in data.values():
            left = a[np.isin(t[a], i)]
            right = b[np.isin(t[b], i)]
            tr = np.searchsorted(i, t[left])
            ask = np.searchsorted(i, t[right])
            assert np.isnan(pred[right]).all()
            pred[right] = mix.forecast(X, Z, tr, ask, labels[left])[0]
    return pred


def transfer(K, t, q, labels, p):
    graph = K[q][:, t]
    assert np.isfinite(p[graph.indices]).all()
    d = labels - np.nan_to_num(p)
    w = np.nan_to_num(p * (1 - p))
    return (graph @ d) / (4 + graph @ w)


def panel(key, data, K, raw, y, g, ids):
    f, p, _ = mix.late_transfer.inputs(key, ids, g, len(y))
    est = np.full((len(NAMES), len(y)), np.nan)
    for k in np.unique(f):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        labels = y[t]
        tree = booking3_eval.inner_teacher(raw[t], g[t], labels, np.arange(len(t)))
        parent = teacher(data, g, t, labels)
        main, other, service, shift = [transfer(w, t, q, labels, parent) for w in K]
        corr = np.stack((main, transfer(K[0], t, q, labels, tree), other, service, shift, -main))
        est[:, q] = np.where(corr == 0, p[q], expit(odds(p[q]) + corr))
    assert np.isfinite(est).all()
    print(key, (((est >= 0.5) == y).sum(1) - ((p >= 0.5) == y).sum()).tolist(), flush=True)
    return p, est


def run():
    x, y, g, ids = mix.booking3.load_manifest()
    data, K = design(x, g)
    raw = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    parts = [panel(k, data, K, raw, y, g, ids) for k in mix.late_transfer.PANELS]
    p = np.stack([v[0] for v in parts])
    arms = np.stack([v[1] for v in parts], axis=1)
    metrics = mix.calibration_average.uncertainty(g[: len(y)], y, p, arms)
    report = {}
    for name, est, (net, ll) in zip(NAMES, arms, metrics, strict=True):
        old = (p >= 0.5) == y
        after = (est >= 0.5) == y
        report[name] = dict(
            net=net.tolist(),
            log_gain=ll.tolist(),
            fixed=(~old & after).sum(1).tolist(),
            harmed=(old & ~after).sum(1).tolist(),
            by_split_log_gain=np.where(y, np.log(est / p), np.log((1 - est) / (1 - p)))
            .sum(1)
            .round(3)
            .tolist(),
        )
        print(name, net, ll, flush=True)
    advance = bool(np.all(metrics[0, :, 1] > 0))
    result = dict(
        protocol="cf43f989",
        panels=mix.late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        results=report,
        advance=advance,
        limits="Only outer-training labels used for inner fits. Shared-query error correlations inspected before the transfer experiment. Outcomes reused across partitions.",
    )
    (REPORT / "same_price_errors.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
