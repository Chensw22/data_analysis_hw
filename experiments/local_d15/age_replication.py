"""Check the fine age bins with fresh trees, shifted cuts and different booking splits."""

import json
import time
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import age_integration as ai, panel_overlap as po
from experiments.local_d15.age_integration import cv, reg

PROTOCOL = "d07ee629"
FRESH = (1441, 1442, 1443)
ARMS = ("original", "earlier", "later", "adult", "young")
STYLES = ("initial", "fresh", "both")


def trial(X, col, t, labels, q):
    age = X[:, col]
    year = np.arange(80)
    freq = np.bincount(age[t[np.isfinite(age[t])]].astype(int), minlength=80)
    cuts = [reg.BASIC + list(range(30 + s, 80, 5))[:10] for s in [0, -2, 2]]
    cv.equal(cuts[0], reg.OLD)
    mask = np.array(
        [(np.digitize(age[q, None], c) == np.digitize(year, c)) & np.isfinite(age[q, None]) for c in cuts]
    )
    i, j = np.where(mask.any(0))
    query = X[q[i]].copy()
    query[:, col] = j
    inputs = np.vstack([X[q], query])
    res = []
    for seeds in [ai.SEEDS, FRESH]:
        p = ai.train(X[t], labels, inputs, seeds)
        orig, other = p[: len(q)], p[len(q) :]
        same = age[q[i]] == j
        np.testing.assert_allclose(other[same], orig[i[same]], rtol=0, atol=1e-12)
        values = []
        for eligible in mask:
            w = eligible[i, j] * freq[j]
            den = np.bincount(i, weights=w, minlength=len(q))
            cv.equal(den > 0, np.isfinite(age[q]))
            z = np.bincount(i, weights=w * other, minlength=len(q))
            values.append(np.divide(z, den, out=orig.copy(), where=den > 0))
        a = np.where(age[q] >= 25, values[0], orig)
        b = np.where(age[q] < 25, values[0], orig)
        res.append(np.stack([orig, *values, a, b]))
    return np.stack([*res, (res[0] + res[1]) / 2])


def panel(X, col, y, g, fold, ref):
    raw = np.full((3, len(ARMS) + 1, len(y)), np.nan)
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[q]).size
        raw[:, :, q] = trial(X, col, t, y[t], q)
    assert ((raw > 0) & (raw < 1)).all()
    d = 0.25 * (logit(raw[:, 1:]) - logit(raw[:, 0:1]))
    pred = np.where(d == 0, ref, expit(logit(ref) + d))
    np.testing.assert_allclose(pred[:, 0] - ref, (pred[:, 3] - ref) + (pred[:, 4] - ref), atol=1e-14, rtol=0)
    return pred, raw


def run():
    x, y, g, ids = cv.b.load_manifest()
    yy, gg, p, names, folds, sha = po.load()
    cv.equal(yy, y)
    cv.equal(gg, g[: len(y)])
    X, col, digest = ai.data(x, g)
    old = json.loads((cv.REPORT / "age_integration.json").read_text())
    assert sha == old["sources"] and digest == old["feature_digest"]
    _, each = np.unique(gg, return_inverse=True)
    results = []
    begin = time.monotonic()
    for name, fold, ref in zip(names, folds, p, strict=True):
        z, raw = panel(X, col, y, gg, fold[each], ref)
        results.append((z, raw))
        print(
            name,
            ((z[:, 0] >= 0.5) == y).sum(1) - ((ref >= 0.5) == y).sum(),
            round(time.monotonic() - begin, 1),
            flush=True,
        )
    out = {}
    for u, style in enumerate(STYLES):
        combos = [(ref, b[0][u]) for ref, b in zip(p, results, strict=True)]
        native = [(a[u, 0], a[u, 1:]) for _, a in results]
        stats = {}
        for key, group, rows in [
            ("earlier", gg, slice(6)),
            ("blocks", (gg - 1) // 128, slice(6)),
            ("nested", gg, slice(6, 8)),
        ]:
            values, _ = cv.up.sleep_propensity.assess(y, group, combos[rows], ARMS)
            for r in values.values():
                r["by_split"] = np.subtract(r["fixed"], r["harmed"]).tolist()
            stats[key] = values
        for k, parts in [("earlier", native[:6]), ("nested", native[6:])]:
            stats["native_" + k] = cv.up.sleep_propensity.assess(
                y, gg, [(p, v[:1]) for p, v in parts], ARMS[:1]
            )[0]["original"]
        out[style] = stats
    for dest, source in [("nested", "stats"), ("native_nested", "native")]:
        rec = out["initial"][dest]
        if dest == "nested":
            rec = rec["original"]
        for field in ("fixed", "harmed", "net", "log_gain", "by_split_log_gain"):
            cv.equal(rec[field], old[source]["old"][field])
    z = out["fresh"]
    ok = all(z[k]["original"][m][1] > 0 for k in ("earlier", "blocks") for m in ("net", "log_gain"))
    ok &= all(
        z["earlier"]["original"][m][0] > max(z["earlier"][o][m][0] for o in ("earlier", "later"))
        for m in ("net", "log_gain")
    )
    ok &= min(z["nested"]["original"]["by_split"] + z["nested"]["original"]["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        panels=names,
        initial=ai.SEEDS,
        fresh=FRESH,
        results=out,
        advance=bool(ok),
        limits="Selected age bins were examined previously on the two nested panels. Earlier folds and new random seeds use the same passenger outcomes.",
    )
    (cv.REPORT / "age_replication.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
