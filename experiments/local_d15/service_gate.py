"""Measure what changes at the existing price gate if only its aligned model gets a new input."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d15 import service_contrast as contrast
from experiments.local_d15.full_roster import cv, sc, ss, tw

NAMES = ("replace", "eligibility", "value", "average")
PROTOCOL = "287b0a18"


def panel(args, f, ref, joint, records):
    x, y, g, ids, cell, _, _, digest = args
    n = len(y)
    count = int(f.max()) + 1
    rows, arrays = joint
    r = rows[rows < n]
    cv.equal(r, rows[: len(r)])
    old, new, price_model = np.full((3, n), np.nan)
    for k, rec in enumerate(records):
        t, q, prior = contrast.split(count, k, f, cell, y, ids, digest)
        old[q] = prior
        path = contrast.OUT / f"{count}_{k}.npz"
        assert cv.b.sha256(path) == rec["sha256"]
        with np.load(path) as z:
            cv.equal(z["q"], q)
            cv.equal(z["labels"], y[t])
            new[q] = z["p"]
        tr, ask = np.flatnonzero(f[r] != k), np.flatnonzero(f[r] == k)
        assert not np.intersect1d(g[r[tr]], g[q]).size
        price_model[r[ask]] = cv.up.pooled_states.fit(arrays, tr, ask, y[r[tr]], "joint")[0]
    for p in (old, new, price_model):
        assert np.isfinite(p[r]).all()
    avg = (old + new) / 2
    elig = np.array([old, new, new, old, avg]) >= 0.60
    eligible = elig & (price_model >= 0.60)
    values = (np.array([old, new, old, new, avg]) + price_model) / 2
    offers = np.where(eligible, values, np.nan)
    root = cv.OUT if count == 6 else tw.OUT
    with np.load(root / "replay.npz") as z:
        base = {k: z[k] for k in ("ranked", "food_density")}
        if count == 6:
            raw, original = z["bases"][1], z["price"][1]
            shift, bill = ss.extras(x, y, g, ids, f)
        else:
            raw, original = z["bases"], z["price"]
            shift, bill = z["shift"], z["bill_estimate"]
    np.testing.assert_allclose(offers[0], original, atol=1e-10, rtol=0, equal_nan=True)
    outputs = np.stack([ss.assemble(base, raw, offer, shift, bill) for offer in offers])
    pred = outputs[:, -1]
    np.testing.assert_allclose(pred[0], ref, atol=1e-10, rtol=0)
    cv.equal(pred[0] >= 0.5, ref >= 0.5)
    score = np.where(np.isfinite(bill), 0.75 * outputs[:, 2] + 0.25 * bill, outputs[:, 2])
    np.testing.assert_allclose(score, pred, atol=1e-12, rtol=0)
    detail = dict(
        eligible=eligible.sum(1).tolist(),
        became_eligible=int((eligible[1] & ~eligible[0]).sum()),
        no_longer_eligible=int((~eligible[1] & eligible[0]).sum()),
        new_probabilities=(abs(pred - ref) > 1e-10).sum(1).tolist(),
        raised=((pred >= 0.5) & (ref < 0.5)).sum(1).tolist(),
        lowered=((pred < 0.5) & (ref >= 0.5)).sum(1).tolist(),
    )
    print(count, detail, flush=True)
    return (ref, pred[1:]), detail


def run():
    args = contrast.data()
    x, y, g, ids = args[:4]
    f, final, _, hashes = sc.inputs(y, g, ids)
    records = json.loads((cv.REPORT / "service_contrast.json").read_text())
    assert records["protocol"] == contrast.PROTOCOL and records["sources"] == hashes
    joint = cv.up.pooled_states.design(x, g)
    panels = []
    info = {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        records_m = records["models"][str(m)]
        assert len(records_m) == m
        part, info[m] = panel(args, f % m, ref, joint, records_m)
        panels.append(part)
    stats, ok = cv.up.sleep_propensity.assess(y, g, panels, NAMES)
    for j, name in enumerate(NAMES):
        s = stats[name]
        s["net_by_split"] = (np.array(s["fixed"]) - s["harmed"]).tolist()
        for h, m in enumerate((6, 12)):
            assert s["fixed"][h] + s["harmed"][h] == info[m]["raised"][j + 1] + info[m]["lowered"][j + 1]
    main = stats[NAMES[0]]
    passed = ok and min(main["net_by_split"]) > 0 and min(main["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        aligned=contrast.PROTOCOL,
        sources=hashes,
        order=["original", *NAMES],
        changes=info,
        results=stats,
        advance=bool(passed),
        limits="Development only. This changes just the aligned probability inside the existing price upgrade.",
    )
    (cv.REPORT / "service_gate.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
