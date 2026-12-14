"""Refine the calibration tree's inner split, holding the entire outer evaluation fixed."""

import json
from unittest.mock import patch
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.fmixed_d14 import run as trees
from experiments.local_d15 import curve as cv


class Refined(GroupKFold):
    def split(self, X, y=None, groups=None):
        assert self.n_splits == 3 and self.shuffle and self.random_state == 20261214
        rng = np.random.default_rng(self.random_state)
        seen = np.zeros(len(X), int)
        for earlier, hold in super().split(X, y, groups):
            names, member = np.unique(groups[hold], return_inverse=True)
            side = (rng.permutation(len(names)) % 2)[member]
            for half in (0, 1):
                q = hold[side == half]
                t = np.sort(np.r_[earlier, hold[side != half]])
                assert np.isin(earlier, t).all() and not np.intersect1d(groups[t], groups[q]).size
                assert t.size + q.size == len(X)
                seen[q] += 1
                yield t, q
        assert (seen == 1).all()


def paired(y, idx, old, new):
    hit0 = (old[idx] >= 0.5) == y[idx]
    hit1 = (new[idx] >= 0.5) == y[idx]
    delta = np.log(np.where(y[idx], new[idx] / old[idx], (1 - new[idx]) / (1 - old[idx])))
    return dict(
        before=int(hit0.sum()),
        after=int(hit1.sum()),
        fixed=int((hit1 & ~hit0).sum()),
        harmed=int((hit0 & ~hit1).sum()),
        net=int(hit1.sum() - hit0.sum()),
        log_gain=round(float(delta.sum()), 5),
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    f = cv.folds(g, n)
    check = json.loads((cv.REPORT / "sixfold.json").read_text())
    path = cv.OUT / "replay.npz"
    assert cv.b.sha256(path) == check["sha256"]
    assert cv.replay.booking3_eval.inner_teacher is trees.inner_teacher
    prior = cv.b.output_dir(False, False, seed=cv.SEED) / "replay.npz"
    with np.load(prior) as a, np.load(path) as b:
        raw, price = b["bases"], b["price"]
        old = [{k: z[k] for k in cv.replay.CHECKPOINTS} for z in (a, b)]
        expected = [base[cv.up.PANELS.index("new")], b["upward_prices"]]
        for z, fold in [(a, f % 3), (b, f)]:
            cv.equal(z["ids"], ids[:n])
            cv.equal(z["fold"], fold)
    zero = cv.at.profiles(x, g)[0][:n] == 4
    details = {}
    parts = []
    for j, fold in enumerate([f % 3, f]):
        ref = old[j]
        ref["upward_prices"] = cv.upgrade(ref, raw[j], price[j])
        np.testing.assert_allclose(ref["upward_prices"], expected[j], atol=1e-10, rtol=0)
        # Only the local tree routine sees the substitute splitter. Restore it after each cross-fit.
        with patch.object(trees, "GroupKFold", Refined):
            pred = cv.replay.crossfit(x, y, g, ids, fold, raw[j])
        for key in ("global_pair", "blend", "ranked"):
            cv.equal(pred[key], ref[key])
        pred["upward_prices"] = cv.upgrade(pred, raw[j], price[j])
        p, q = ref["upward_prices"], pred["upward_prices"]
        parts.append((p, q[None]))
        stages = {k: paired(y, slice(None), ref[k], pred[k]) for k in list(pred)[3:]}
        details[str(fold.max() + 1)] = dict(
            stages=stages,
            earth_no_positive=paired(y, zero, p, q),
            by_fold=[paired(y, fold == k, p, q) for k in np.unique(fold)],
        )
        print(stages, flush=True)
    stats, ok = cv.up.sleep_propensity.assess(y, g, parts, ["refined"])
    advance = ok and all(
        z["stages"]["upward_prices"][m] > 0 for z in details.values() for m in ["net", "log_gain"]
    )
    result = dict(
        protocol="27705f29",
        source_sha256=check["sha256"],
        outer=details,
        order=["mean", "lower", "upper"],
        joint=stats["refined"],
        advance=bool(advance),
        limits="Same development labels in both partitions. Inner teachers exclude each training passenger's order. Outer fits exclude every validation order.",
    )
    (cv.REPORT / "inner_size.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
