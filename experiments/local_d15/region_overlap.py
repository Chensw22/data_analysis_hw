"""Nested order-held calibration for agreement between regional and late adjustments."""

import json
import numpy as np
from scipy.special import logit, expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import stage_calibration as sc, cabin_transfer as ct

PROTOCOL = "fee68131"
NAMES = ("interaction", "late", "region", "joint", "margin", "solo")


def inputs():
    x, y, g, ids = sc.cv.b.load_manifest()
    n = len(y)
    f, final, features, hashes = sc.inputs(y, g, ids)
    mask = (sc.cv.at.profiles(x, g)[0][:n] == 4) & x.Deck.iloc[:n].eq("G").fillna(False).to_numpy(bool)
    solo = np.bincount(g)[g[:n]] == 1
    sc.cv.equal(mask.sum(), 1680)
    sc.cv.equal((mask & solo).sum(), 883)
    r = features[2][:, :, 0]
    d = features[2][:, :, sc.STAGES.index("trappist") :].sum(2)
    a = logit(final) - d
    for k, path in enumerate([sc.cv.b.output_dir(False, False, seed=sc.cv.SEED), sc.cv.OUT, sc.tw.OUT]):
        with np.load(path / "replay.npz") as z:
            np.testing.assert_allclose(a[k], logit(z["trappist"]), atol=1e-12, rtol=0)
            np.testing.assert_allclose(r[k], logit(z["blend"]) - logit(z["global_pair"]), atol=1e-12, rtol=0)
    return y, g, f, final, mask, solo, r, d, a, hashes


def changes(y, p, a, i):
    old = expit(a[i])
    target = y[i]
    was = (old >= 0.5) == target
    now = (p[i] >= 0.5) == target
    gain = np.log(np.where(target, p[i] / old, (1 - p[i]) / (1 - old)))
    return dict(
        n=int(i.sum()),
        fixed=int((~was & now).sum()),
        harmed=int((was & ~now).sum()),
        net=int(now.sum() - was.sum()),
        log_gain=round(float(gain.sum()), 6),
    )


def describe(y, final, a, r, d, mask, solo):
    report = {}
    for j, m in enumerate((3, 6, 12)):
        data = {}
        same = r[j] * d[j] > 0
        for label, sel in (("solo", solo), ("party", ~solo)):
            for direction, u in (("agree", same), ("other", ~same)):
                data[label + "_" + direction] = changes(y, final[j], a[j], mask & sel & u)
        total = changes(y, final[j], a[j], mask)
        for key, value in total.items():
            assert abs(sum(v[key] for v in data.values()) - value) < 3e-6
        data["total"] = total
        report[m] = data
    return report


def design(mask, solo, r, d, a):
    v = d * np.tanh(2 * r) * np.tanh(2 * d)
    margin = d * np.tanh(2 * a) * np.tanh(2 * d)
    return [
        np.stack(cols, axis=2) * mask[None, :, None]
        for cols in ((v,), (d,), (r,), (d, v), (margin,), (v * solo,))
    ]


def run():
    y, g, f, final, mask, solo, r, d, a, hashes = inputs()
    movements = describe(y, final, a, r, d, mask, solo)
    X = design(mask, solo, r, d, a)
    parts, coef = [], {}
    for m in (6, 12):
        (old, new), weights = sc.predict(y, g, f, final, X, m)
        np.testing.assert_allclose(old[None, ~mask].repeat(len(X), 0), new[:, ~mask], atol=1e-14, rtol=0)
        new[:, ~mask] = old[~mask]
        parts.append((old, new))
        coef[m] = [v["weights"][0] for v in weights]
    stats, advance = ct.summarize(y, g, final, parts, ~mask, NAMES)
    for v in stats.values():
        sc.cv.equal(v.pop("paid"), [0, 0])
        sc.cv.equal(v.pop("unpaid"), v["net_by_split"])
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        movements=movements,
        interaction_coefficients=coef,
        stats=stats,
        advance=advance,
        limits="Development only. The two validation panels share outcomes. The late difference includes child and companion terms as well as neighboring cabins. Other includes exact ties.",
    )
    (sc.cv.REPORT / "region_overlap.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
