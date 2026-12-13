"""Adult age contrasts. Keep the two primary rules fixed for booking3."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14.booking3 import DIR, split
from experiments.local_d14.itinerary import training, inputs, inner_teacher
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, compare, odds
from experiments.local_d14.small_charges import export
from experiments.roster_cells_d14.worker import profiles, load_manifest
from experiments.zone_d14.assess import paired
from scored_neighborhood_incumbent import proxy, adjustments


def features(x, g, cut):
    cell = profiles(x, g)[0]
    age = x.Age.to_numpy()
    younger = (age >= 25) & (age < cut)
    older = age >= cut
    pay = cell < 4
    earth = cell == 4
    assert not np.any((younger | older) & np.isnan(age))
    return dict(
        paid=pay & younger,
        unbilled=earth & older,
        common=(pay & younger) | (earth & older),
        symmetric=(younger.astype(float) - older) * (pay.astype(float) - earth),
        contrast=(younger.astype(float) - older) * (cell < 3),
        all_payers=(younger.astype(float) - older) * pay,
    )


def align(x, y, g, ids):
    yield from training(x, y, g)
    demo = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    for k in range(3):
        t, q = split(g, len(y), k)
        yield "third", t, q, inner_teacher(demo, g, y, t)


def fit(x, y, g, ids):
    panels = {}
    signals = {f"{name}_{cut}": v for cut in (35, 40, 45) for name, v in features(x, g, cut).items()}
    design = np.stack(list(signals.values())).astype(float)
    for tag, t, q, p in align(x, y, g, ids):
        assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
        w = design[:, t]
        grad = w @ (y[t] - p[t])
        curv = (w * w) @ (p[t] * (1 - p[t]))
        pred = panels.setdefault(tag, {})
        for penalty in (8, 16, 32):
            shifts = design[:, q] * (grad / (penalty + curv))[:, None]
            for key, v in zip(signals, shifts, strict=True):
                out = pred.setdefault(f"{key}_{penalty}", np.full(len(g), np.nan))
                assert np.isnan(out[q]).all()
                out[q] = v
            for cut in (35, 40, 45):
                pred[f"separate_{cut}_{penalty}"] = (
                    pred[f"paid_{cut}_{penalty}"] + pred[f"unbilled_{cut}_{penalty}"]
                )
    return panels


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    with np.load(CACHE / "payer_age.npz") as z, np.load(ART / "local_d14/reference.npz") as h:
        for source in (z, h):
            for key, v in dict(ids=ids, y=y, group=g).items():
                np.testing.assert_array_equal(source[key], v)
        p, a, old = z["chosen"], z["aligned"], h["primary"]
    i, truth, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(i, ids)
    np.testing.assert_array_equal(truth, y)
    alt = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(alt[:n]), known)
    refs = dict(mixed=p, aligned=a, legacy=old, alternate=alt)
    with np.load(DIR / "comparison.npz") as z:
        for key, v in dict(ids=ids[:n], y=y, group=g[:n]).items():
            np.testing.assert_array_equal(z[key], v)
        refs["third"] = z["payer_age"]
    panels = fit(x, y, g, ids)
    core = ("separate_40_16", "contrast_40_16")
    report = dict(
        protocol="Compare two exploratory rules after observing the first two panels. Separate corrects all paying ages 25 to 39 and Earth nonpositive spend ages 40 and over with two coefficients. Contrast uses a single opposite-sign coefficient for payers from Earth or Mars in the two age ranges. Exclude missing ages. Fit on inner group-held CatBoost residuals at penalty 16.",
        limits="Screened adult cuts, scopes and sign conventions on repeated development labels. The two listed rules were fixed before evaluating the third partition. All panels use previously seen passengers. The other rows are sensitivity checks and are ineligible for selection. Do not change the submission queue.",
        primary={},
        sensitivity={},
        values=["net", "log_gain"],
    )
    for name, full in panels["full"].items():
        f, u, h, d = [panels[k][name][:n] for k in ("fresh", "alt", "fold", "third")]
        changes = dict(mixed=(f + u) / 2, aligned=f, legacy=h, alternate=u, third=d)
        rows = {}
        summary = {}
        for k, b in refs.items():
            valid = np.isfinite(b[:n])
            delta = changes[k]
            np.testing.assert_array_equal(np.isfinite(delta), valid)
            row = compare(y, b, delta, np.flatnonzero(valid))
            summary[k] = [row["net"], row["log_gain"]]
            if name in core:
                row["orders"] = paired(g, y, b[:n], delta)
                if k in ("mixed", "aligned", "third"):
                    v = expit(odds(b[:n]) + delta)
                    row["correct"] = int(((v >= 0.5) == y).sum())
                    row["accuracy"] = row["correct"] / n
                rows[k] = row
        report["sensitivity"][name] = summary
        if name not in core:
            continue
        val = full[n:]
        accept = all(rows[k]["net"] > 0 and rows[k]["log_gain"] > 0 for k in ("mixed", "aligned", "third"))
        detail = dict(
            results=rows,
            coefficients=np.unique(val).tolist(),
            passed_local=accept,
            changes_on_parent=int(((odds(old[n:]) + val >= 0) != (old[n:] >= 0.5)).sum()),
        )
        report["primary"][name] = detail
        if accept:
            out = {}
            for key, b in (("mixed", p), ("aligned", a)):
                out[key] = expit(odds(b) + np.r_[changes[key], val])
                rows[key].update(stats(y, g, b, out[key]))
            np.testing.assert_allclose(out["mixed"][n:], out["aligned"][n:], atol=1e-12, rtol=0)
            dest = "adult_" + name.split("_")[0]
            detail["test"] = export(dest, ids[n:], out["mixed"][n:], old[n:] >= 0.5)
            np.savez_compressed(
                CACHE / (dest + ".npz"), ids=ids, group=g, y=y, chosen=out["mixed"], aligned=out["aligned"]
            )
        print(name, summary, accept)
    (REPORT / "adult_age.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
