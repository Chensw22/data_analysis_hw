"""Replay global and regional eight-member substitutions within each of five archived fits."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import same_vote as sv
from experiments.local_d15 import curve as cv
from experiments.local_d15.inner_size import paired
from experiments.roster_cells_d14.worker import split

ARMS = ("base", "global8", "regional8", "both8")
PROTOCOL = "49e027a2"


def forecasts(x, y, g, ids, cell, k):
    tag = "full" if k == "full" else f"fold{k}"
    t, q = split(tag)
    if tag == "full":
        cv.equal(t, np.arange(len(y)))
        cv.equal(q, np.arange(len(y), len(ids)))
    assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
    first, second = sv.global_scores(tag, t, q, ids)
    with np.load(sv.ART / f"causilo_native_eight_d03/{k}.npz") as z:
        cv.equal(z["train"], t)
        cv.equal(z["ids"], ids[q])
        native = z["p"].astype(float)
    region, new, earth = np.full((3, len(q)), np.nan)
    for j in range(6):
        path = sv.ORDINARY / f"{tag}_cluster{j}.npz"
        with np.load(path) as a, np.load(sv.ART / "causilo_eight_context_members_d03" / path.name) as b:
            assert len(np.unique(a["train"])) == len(a["train"]) == 2048 and np.isin(a["train"], t).all()
            assert sv.sha256(path) == b["source_sha256"].item()
            cv.equal(a["query"], b["q"])
            cv.equal(ids[b["q"]], b["ids"])
            loc = np.searchsorted(q, b["q"])
            cv.equal(q[loc], b["q"])
            assert np.isnan(region[loc]).all()
            region[loc], new[loc] = a["p"], b["p"]
    with np.load(sv.ART / f"roster_cells_d14/{tag}.npz") as z:
        idx = cell[q] < 2
        for key, val in dict(
            t=t, q=q, ids=ids[q], labels=y[t], weights=cv.b.WEIGHT, train_cell=cell[t], cell=cell[q]
        ).items():
            cv.equal(z[key], val)
        # The second arm in the all-cell cache has the full ranked bill and companion table.
        earth[idx] = z["pred"][1, idx]
    assert np.isfinite([first, second, native, region, new]).all()
    result = []
    for i in range(4):
        global_p = native if i & 1 else (first + second) / 2
        raw = [global_p, new if i & 2 else region, earth]
        stages = cv.replay.predict(x, g, ids, t, y[t], q, raw)
        result.append(np.stack([stages[key] for key in cv.replay.CHECKPOINTS]))
    print(tag, len(t), len(q), flush=True)
    return q, np.stack(result)


def run():
    x, y, g, ids = cv.b.load_manifest()
    cell = cv.at.profiles(x, g)[0]
    n = len(y)
    fold = np.full(n, -1, int)
    stages = cv.replay.CHECKPOINTS
    scores = np.full((4, len(stages), n), np.nan)
    for k in range(5):
        q, pred = forecasts(x, y, g, ids, cell, k)
        assert (fold[q] < 0).all()
        fold[q] = k
        scores[:, :, q] = pred
    i = np.flatnonzero(fold >= 0)
    assert len(i) == 8532 and np.isfinite(scores[:, :, i]).all()
    cv.equal(((scores[:2, 0][:, i] >= 0.5) == y[i]).sum(1), [7131, 7139])
    missed = np.flatnonzero(fold < 0)
    missing = dict(deck_g=int(x.Deck.iloc[missed].eq("G").sum()), no_positive=int((cell[missed] >= 4).sum()))
    _, test = forecasts(x, y, g, ids, cell, "full")
    base = scores[0, -1]
    parts = [(base[i], scores[1:, -1][:, i])]
    stats, _ = cv.up.sleep_propensity.assess(y[i], g[i], parts, ARMS[1:])
    results = {}
    for j, name in enumerate(ARMS[1:], 1):
        deltas = {key: paired(y, i, scores[0, k], scores[j, k]) for k, key in enumerate(stages)}
        by_fold = [paired(y, fold == k, base, scores[j, -1]) for k in range(5)]
        assert sum(r["net"] for r in by_fold) == stats[name]["net"][0]
        results[name] = dict(
            stages=deltas,
            by_fold=by_fold,
            paired=stats[name],
            test_flips=int(np.sum((test[0, -1] >= 0.5) != (test[j, -1] >= 0.5))),
        )
    report = dict(
        protocol=PROTOCOL,
        covered=len(i),
        omitted=n - len(i),
        omitted_profiles=missing,
        test_count=test.shape[-1],
        order=["total", "lower", "upper"],
        arms=results,
        advance=all(stats["global8"][key][0] > 0 for key in ("net", "log_gain")),
        limits="Historical coverage only. Predictions end at food density. The five fits have unequal training sizes and were used for development. All scoring rows were excluded by order from each fit.",
    )
    print(json.dumps({name: v["stages"]["food_density"] for name, v in results.items()}), flush=True)
    (cv.REPORT / "native_views.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
