"""Check decision boundaries around the four-model correction without refitting."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_vote as m
from experiments.local_d14.four_vote import up, REPORT

ARMS = ("original", "strict", "relaxed", "majority", "no_food", "extra")
NEAR = ARMS[1:4]


def variants(inputs, refit, pair, joint, pooled):
    (p, root), raw, paid, food = inputs
    common = (np.minimum.reduce([*pair, joint, pooled]) >= 0.60) & (p < 0.5) & (root < 0.5)
    narrow = common & (np.maximum.reduce([*raw[:2], paid]) < 0.5)
    main = narrow & (food < 0.5)
    use = np.stack(
        [
            main,
            narrow & (food < 0.45),
            narrow & (food < 0.55),
            narrow & ((refit < 0.5).sum(0) >= 4),
            narrow,
            common & ~main,
        ]
    )
    assert np.isfinite(refit).all() and refit.shape == (6, len(p))
    value = ((pair[0] + pooled) + (pair[1] + joint)) * 0.25
    out = np.where(use, value, p)
    up.equal(out[0], m.rules(*inputs, pair, joint, pooled)[0])
    return use, out


def historical(eta, raw, stages, inner, pair, joint, pooled, cell, j):
    blend = (raw[0] + raw[1]) / 2
    paid = np.where(cell < 2, (blend + raw[2]) / 2, blend)
    flags = []
    for v in (False, True):
        root = m.same_vote.reference(eta, v)
        p = up.extra.decisions(np.zeros(len(eta), int), stages, inner, root)[0]
        use, _ = variants(
            ((p[j], root[j]), raw[:, j], paid[j], stages[-1, j]), inner[:, -1, j], pair, joint, pooled
        )
        flags.append(use)
    return np.stack(flags)


def matched(x, y, g, ids, predict, valid):
    changes, people, _ = m.history_parts(x, y, g, ids, predict, valid, historical)
    labels = y[np.concatenate(people)]

    def bound(u):
        gains = u * (2 * labels.astype(int) - 1)
        return [int(gains.min(0).sum()), int(gains.max(0).sum())]

    flags = np.concatenate(changes, axis=-1)
    return {
        name: dict(net=bound(f), added=bound(f & ~flags[:, 0]), dropped=bound(~f & flags[:, 0]))
        for name, f in zip(ARMS, flags.transpose(1, 0, 2), strict=True)
    }


def panel(key, x, y, g, ids, predict, reg, valid):
    fold, data = up.source(key, x, y, g, ids)
    refit = up.extra.refits(None, key, x, y, g, ids, fold, data[2])[:, -1]
    offset = len(y) if key == "test" else 0
    rows = np.arange(len(fold)) + offset
    i = rows[valid[rows]]
    full = np.full((2, len(ids)), np.nan)
    for k in np.unique(fold):
        t = np.arange(len(y)) if offset else rows[fold != k]
        j, a, b = predict(t, rows[fold == k], True)
        full[:, j] = np.stack([a, b])
    assert np.isfinite(full[:, i]).all()
    inputs = m.labels(data, i, offset)
    scores = np.vstack([reg[key][:, i], full[:, i]])
    use, out = variants(inputs, refit[:, i - offset], scores[:2], *scores[2:])
    return i, data[0], use, out, scores


def run():
    prev = json.loads((REPORT / "four_vote.json").read_text())
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = m.u.setup(x, y, g, ids)
    parts = []
    selected = []
    for key in up.PANELS:
        i, p, use, out, _ = panel(key, x, y, g, ids, predict, reg, valid)
        up.equal(i, np.flatnonzero(valid[: len(y)]))
        parts.append((p[i], out))
        selected.append(use)
    metrics, _ = up.sleep_propensity.assess(y[i], g[i], parts, ARMS)
    assert metrics["original"] == prev["development"]["metrics"]["all"]
    orig = np.stack(selected)[:, 0]

    def impact(mask):
        return dict(unique=up.selected(mask.any(0), y[i]), occurrences=up.selected(mask, y[i]))

    compare = {
        name: dict(total=impact(u), added=impact(u & ~orig), dropped=impact(~u & orig))
        for name, u in zip(ARMS, np.stack(selected, axis=1), strict=True)
    }
    hist = matched(x, y, g, ids, predict, valid)
    assert hist["original"]["net"] == prev["matched"]["bounds"]
    i, p, use, out, scores = panel("test", x, y, g, ids, predict, reg, valid)
    up.equal(ids[i[use[0]]], prev["test"]["ids"])
    test = {
        name: dict(
            count=int(mk.sum()), added=ids[i[mk & ~use[0]]].tolist(), dropped=ids[i[~mk & use[0]]].tolist()
        )
        for name, mk in zip(ARMS, use, strict=True)
    }
    assert test["extra"]["count"] == 7
    keep = all(metrics[key]["net"][0] > 0 and hist[key]["net"][0] > 0 for key in NEAR)
    extra = metrics["extra"]
    expand = extra["net"][1] > 0 and extra["log_gain"][1] > 0 and hist["extra"]["net"][0] > 0
    report = dict(
        protocol="50c2b380",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        metrics=metrics,
        compare=compare,
        historical=hist,
        test=test,
        retain=keep,
        expand=expand,
        limits="Overlapping development sets. Historical bounds vary only the binary vote. Added and dropped are relative to the original rule in each split. Extra is a disjoint alternative group.",
    )
    print(hist, test, keep, expand, flush=True)
    (REPORT / "four_boundary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
