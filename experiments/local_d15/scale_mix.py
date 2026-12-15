"""Transfer one shrinkage coefficient between two successive increases in training size."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import curve as cv, twelvefold as tw
from experiments.local_d15.inner_size import paired


def fit(small, large, labels):
    d = logit(small) - logit(large)
    gradient = d @ (labels - large)
    information = (d * d) @ (large * (1 - large))
    return float(np.clip(gradient / (16 + information), 0, 1))


def vote_groups(z, y, g, ids, fold):
    """Retrospective coverage only. No selection or calibration uses these outcomes."""
    early = [*cv.replay.CHECKPOINTS, "prices", "bills", "neighbors"]
    extra = np.full((3, len(y)), np.nan)
    for k in range(12):
        q = np.flatnonzero(fold == k)
        for j, tag in enumerate((*cv.b.SEEDS, "aligned")):
            with np.load(tw.OUT / f"{k}_{tag}.npz") as saved:
                cv.equal(saved["q"], q)
                cv.equal(saved["ids"], ids[q])
                cv.equal(saved["t"], np.flatnonzero(fold != k))
                cv.equal(saved["labels"], y[saved["t"]])
                extra[j, q] = saved["p"]
    cv.equal(extra[:2].mean(0), z["global_pair"])
    groups = {
        "previous": z["previous"],
        "twelve": z["combined"][None],
        "intermediate": np.stack([z[k] for k in early]),
        "region_earth_bill": np.vstack([z["bases"][1:], z["bill_estimate"]]),
        "seeds_aligned": extra,
        "crossed": np.stack([z["bases_only"], z["post_only"]]),
    }
    return groups


def agreement(z, y, g, ids, fold):
    groups = vote_groups(z, y, g, ids, fold)
    total = 0
    correct = np.zeros(len(y), bool)
    counts = {}
    for name, probs in groups.items():
        total += len(probs)
        correct |= (np.isfinite(probs) & ((probs >= 0.5) == y)).any(axis=0)
        counts[name] = dict(
            outputs=total, still_wrong=int((~correct).sum()), orders=len(np.unique(g[: len(y)][~correct]))
        )
    # Independent check through the extremal class probabilities available for each row.
    matrix = np.vstack(list(groups.values()))
    possible = np.where(y, np.nanmax(matrix, axis=0) >= 0.5, np.nanmin(matrix, axis=0) < 0.5)
    cv.equal(correct, possible)
    return dict(
        cumulative=counts,
        correct_upper_bound=int(correct.sum()),
        wrong_by_label=np.bincount(y[~correct]).tolist(),
        short_of_98=int(np.ceil(0.98 * len(y)) - correct.sum()),
        scope="Oracle over these 26 fixed predictions only. Missing predictions give no vote. Not a deployable score or a limit for new models.",
    )


def run():
    _, y, g, ids = cv.b.load_manifest()
    n = len(y)
    fold = tw.folds(g, n)
    path = tw.OUT / "replay.npz"
    primary = json.loads((cv.REPORT / "twelvefold.json").read_text())
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    assert cv.b.sha256(path) == primary["sha256"]
    with np.load(path) as z:
        cv.equal(z["ids"], ids[:n])
        cv.equal(z["fold"], fold)
        coverage = agreement(z, y, g, ids, fold)
        previous, large = z["previous"], z["combined"]
    cv.equal(((previous >= 0.5) == y).sum(1), old["correct"][-1])
    assert int(((large >= 0.5) == y).sum()) == primary["stages"]["combined"]["after"]
    small, medium = (previous[old["panels"].index(key)] for key in ("new", "sixfold"))
    equal_mix = (medium + large) / 2
    weights = []
    pred = np.full(n, np.nan)
    for k in range(12):
        q = np.flatnonzero(fold == k)
        cal = np.flatnonzero(fold == (k + 6) % 12)
        assert not np.intersect1d(g[cal], g[q]).size
        for count in (3, 6):
            training = np.flatnonzero(fold % count != k % count)
            assert not np.intersect1d(g[training], g[np.r_[q, cal]]).size
        a = fit(small[cal], medium[cal], y[cal])
        weights.append(a)
        pred[q] = expit((1 - a) * logit(large[q]) + a * logit(medium[q]))
    assert np.isfinite(pred).all()
    results = {}
    for name, p in (("twelve", large), ("equal_mix", equal_mix)):
        stats, _ = cv.up.sleep_propensity.assess(y, g, [(p, pred[None])], [name])
        results[name] = dict(
            overall=paired(y, slice(None), p, pred),
            paired=stats[name],
            by_fold=[paired(y, fold == k, p, pred) for k in range(12)],
        )
    advance = all(row["overall"][metric] > 0 for row in results.values() for metric in ("net", "log_gain"))
    report = dict(
        protocol="1879c020",
        source_sha256=primary["sha256"],
        coefficients=weights,
        retrospective=coverage,
        order=["total", "lower", "upper"],
        results=results,
        advance=advance,
        limits="Uses only the other half of each held sixth to estimate the mixing weight. Prior development labels were reused. The ratios of training sizes differ between calibration and evaluation.",
    )
    print(weights, advance)
    (cv.REPORT / "scale_mix.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
