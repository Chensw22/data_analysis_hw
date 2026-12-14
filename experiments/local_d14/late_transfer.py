"""Transfer decisions only where the final adjustment increased relative confidence."""

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, booking3_eval, confidence_rank, submit_replay
from experiments.local_d14.roster_contrasts import CACHE, REPORT, sha256, odds, paired
from online_iteration_d11 import replay

PANELS = ("aligned", "third", "repeat", "block", "macro", "new")


def change(before, after, parent, ranked=True):
    agree = (parent >= 0.5) == (before >= 0.5)
    use = agree & ((before >= 0.5) != (after >= 0.5))
    if ranked:
        use &= rankdata(abs(after - 0.5)) > rankdata(abs(before - 0.5))
    return np.where(use, after, parent)


def inputs(key, ids, g, n):
    fold, after, bases, pair = confidence_rank.inputs(key, ids, g, n)
    if key == "new":
        src = booking3.output_dir(False, False, seed=submit_replay.SEED) / "replay.npz"
    elif key == "macro":
        src = booking3.output_dir(False, False, macro=True) / "comparison.npz"
    else:
        src = CACHE / "trappist.npz"
    with np.load(src) as z:
        np.testing.assert_array_equal(z["ids"][:n], ids[:n])
        before = z["trappist" if key in ("macro", "new") else key][:n]
        if "fold" in z:
            np.testing.assert_array_equal(z["fold"], fold)
    references = dict(
        before=before,
        ranked=bases["ranked"],
        global_pair=pair,
        regional=2 * bases["blend"] - pair,
        payer_age=bases["payer_age"],
    )
    return fold, after, references


def panel(key, ids, g, y):
    n = len(y)
    fold, after, references = inputs(key, ids, g, n)
    before = references["before"]
    results = {}
    for name, parent in references.items():
        result = {}
        for gate in (True, False):
            pred = np.full(n, np.nan)
            for k in np.unique(fold):
                q = fold == k
                pred[q] = change(before[q], after[q], parent[q], gate)
            assert np.isfinite(pred).all()
            row = booking3_eval.summary(y, g, fold, parent, pred)
            if gate:
                row["blocks128"] = paired((g - 1) // 128, y, parent, odds(pred) - odds(parent))["interval"]
                result.update(row)
            else:
                result["no_rank_net"] = row["net"]
        results[name] = result
    print(
        key,
        [(v["net"], v["no_rank_net"]) for v in results.values()],
        results["before"]["by_fold"],
        flush=True,
    )
    return results


def official(ids):
    path = confidence_rank.PRIOR
    assert (
        sha256(path / "submission.csv") == "b0c71d1c346afa2238bcd33dcd2e2ea24b2048065ea35680d352855c6e1dfead"
    )
    with np.load(path / "prediction_packet.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        parent = replay(z)
    np.testing.assert_array_equal(parent >= 0.5, pd.read_csv(path / "submission.csv").Transported)
    return parent


def stability(x, y, g, ids):
    n = len(y)
    q = np.arange(n, len(g))
    parent = official(ids[q])
    with np.load(CACHE / "aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        raw = [z[k][q] for k in ("global_pair", "regional", "ranked")]
    with np.load(CACHE / "food_density.npz") as z, np.load(CACHE / "trappist.npz") as a:
        for archive in [z, a]:
            np.testing.assert_array_equal(archive["ids"], ids)
        before = a["aligned"][q]
        after = z["aligned"][q]
    pred = change(before, after, parent)
    main = (pred >= 0.5) != (parent >= 0.5)
    full = change(before, after, parent, False)
    hits = []
    details = []
    for opt in [dict(seed=submit_replay.SEED), dict(macro=True)]:
        for k in range(3):
            t, _ = booking3.split(g, n, k, **opt)
            stages = submit_replay.predict(x, g, ids, t, y[t], q, raw)
            trial = change(stages["trappist"], stages["food_density"], parent)
            flip = (trial >= 0.5) != (parent >= 0.5)
            hits.append(flip[main])
            details.append(dict(train=len(t), changed=int(flip.sum()), kept=int(flip[main].sum())))
            print(opt, k, details[-1], flush=True)
    return dict(
        changed=int(main.sum()),
        up=int((main & (pred >= 0.5)).sum()),
        no_rank=int(np.sum((full >= 0.5) != (parent >= 0.5))),
        refits=details,
        repeat_count_histogram=np.bincount(np.sum(hits, axis=0), minlength=7).tolist(),
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    report = dict(
        protocol="8d40a53",
        limits="The local trappist stage is not the public entry with that name. Only test-set changes use 59789584. Test stability varies the training bookings for the corrections at fixed full-data base probabilities. Validation is adaptive.",
    )
    report["panels"] = {k: panel(k, ids, g, y) for k in PANELS}
    report["test"] = stability(x, y, g, ids)
    print(report["test"]["repeat_count_histogram"])
    (REPORT / "late_transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
