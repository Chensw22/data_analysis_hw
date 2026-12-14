"""Estimate a cabin effect on orders outside each Causilo context."""

import argparse
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, booking3_eval
from experiments.local_d14.roster_contrasts import CACHE, profiles
from experiments.earth_d14.worker import split

TAGS = [f"fresh{i}" for i in range(4)] + [f"fold{i}" for i in range(5)] + ["full"]
OUT = CACHE / "donor_3c36523"
equal = np.testing.assert_array_equal


def geometry(x):
    lane = (x.Deck + x.Side).fillna("?").to_numpy(str)
    pos = x.CabinNumber.fillna(-1).to_numpy(int)
    assert np.array_equal(lane == "?", pos < 0)
    return lane, pos


def field(geo, orders, donors, residual, variance, target):
    """Use donor scores only. Register the control on the same observed cabin numbers."""
    lane, pos = geo
    features = np.zeros((2, len(target)))
    for key in np.unique(lane[target]):
        if key == "?":
            continue
        active = lane[donors] == key
        dest = np.flatnonzero(lane[target] == key)
        if not active.any():
            continue
        src = donors[active]
        _, idx, cnt = np.unique(orders[src], return_inverse=True, return_counts=True)
        weight = 1 / cnt[idx]
        grid = np.unique(pos[lane == key])
        dist = (grid[:, None] - pos[src]) / 90.0
        kernel = np.exp(-0.5 * dist**2)
        effect = (kernel @ (residual[active] * weight)) / (3 + kernel @ (variance[active] * weight))
        cols = np.searchsorted(grid, pos[target[dest]])
        features[0, dest] = effect[cols]
        features[1, dest] = effect[(cols + len(grid) // 2) % len(grid)]
    return features


def signal(X, geo, g, t, labels, q, cell):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    rows = np.r_[t, q]
    values = np.full((2, len(rows)), np.nan)
    counts = []
    for j in range(6):
        keep = cell[rows] == j
        target = rows[keep]
        use = ~np.isin(g[t], g[target])
        donors = t[use]
        assert not (cell[donors] == j).any() and not np.intersect1d(g[donors], g[target]).size
        y = labels[use]
        prob = booking3_eval.inner_teacher(X[donors], g[donors], y, np.arange(len(y)))
        values[:, keep] = field(geo, g, donors, y - prob, prob * (1 - prob), target)
        counts.append(len(y))
    assert np.isfinite(values).all()
    return rows, values, np.array(counts)


def worker(tags, control):
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    torch.set_num_threads(3)
    assert booking3.sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    assert x.shape[1] == 15 and "Transported" not in x
    cell = profiles(x, g)[0]
    X = booking3_eval.inputs(x, g)[0]
    geo = geometry(x)
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    for tag in tags:
        t, q = split(tag)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        source = OUT / (tag + ".npz")
        dest = OUT / (("shift_" if control else "") + tag + ".npz")
        spec = dict(
            ids=ids[q],
            t=t,
            q=q,
            labels=y[t],
            train_cell=cell[t],
            cell=cell[q],
            weights=booking3.WEIGHT,
            seed=441,
        )
        if dest.is_file():
            with np.load(dest) as z:
                for k, v in spec.items():
                    equal(z[k], v)
                equal(z["control"], control)
            continue
        if control:
            with np.load(source) as z:
                for k, v in spec.items():
                    equal(z[k], v)
                columns, counts = z["columns"], z["counts"]
                rows = np.r_[t, q]
        else:
            rows, columns, counts = signal(X, geo, g, t, y[t], q, cell)
        view = x.copy()
        view["other_orders"] = np.nan
        view.loc[rows, "other_orders"] = columns[int(control)]
        pred = np.full(len(q), np.nan)
        print(tag, "donors", *counts, flush=True)
        for j in range(6):
            a = t[cell[t] == j]
            loc = np.flatnonzero(cell[q] == j)
            assert len(a) <= 2048 and len(loc) > 0
            pred[loc] = booking3.forecast(view.iloc[a], y[a], view.iloc[q[loc]], 441)[:, 1]
        assert ((pred > 0) & (pred < 1)).all()
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, **spec, pred=pred, columns=columns, counts=counts, control=control, peak=peak
        )
        tmp.replace(dest)
        print(tag, len(q), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def read(tag, t, q, y, g, ids, cell, shift):
    from experiments.local_d14.payer_increment import local

    old, _ = local(tag, t, q, y, g, ids, cell)
    path = OUT / (("shift_" if shift else "") + tag + ".npz")
    with np.load(path) as z:
        for k, v in dict(
            ids=ids[q],
            t=t,
            q=q,
            labels=y[t],
            train_cell=cell[t],
            cell=cell[q],
            weights=booking3.WEIGHT,
            seed=441,
            control=shift,
        ).items():
            equal(z[k], v)
        for j in range(6):
            same = g[np.r_[t, q]]
            targets = same[cell[np.r_[t, q]] == j]
            equal(z["counts"][j], (~np.isin(g[t], targets)).sum())
        if shift:
            with np.load(OUT / (tag + ".npz")) as main:
                equal(z["columns"], main["columns"])
        return old, z["pred"], int(z["peak"])


def evaluate(key, shift=False):
    from experiments.local_d14 import cabin_exposure, extra_transfer, late_stable
    from experiments.local_d14.roster_contrasts import odds
    from scipy.special import expit

    x, y, g, ids = booking3.load_manifest()
    cell = profiles(x, g)[0]
    rows = []
    folds = []
    pairs = {}
    checks = []
    peaks = []

    def add(name, a, b):
        pairs.setdefault(name, []).append(np.stack((a, b)))

    for j, (t, q, parents, s, h) in enumerate(cabin_exposure.sources(key, x, y, g, ids)):
        tag = "full" if key == "test" else ("fresh" if key == "aligned" else "fold") + str(j)
        old, new, peak = read(tag, t, q, y, g, ids, cell, shift)
        rows.append(q)
        folds.append(np.full(len(q), j))
        peaks.append(peak)
        d = 0.5 * (odds(new) - odds(old))
        add("native", old, new)
        add("local", s[-1], expit(odds(s[-1]) + d))
        for name, p in parents.items():
            best = extra_transfer.decisions(np.zeros(len(q), int), s, h, p)[0]
            locked = (p >= 0.5) != (best >= 0.5)
            revised = np.where(locked, best, expit(odds(best) + d))
            if key == "test":
                known, scored = late_stable.scored()
                equal(ids[q], known)
                np.testing.assert_allclose(best, scored, atol=1e-12, rtol=0)
                equal(revised[locked], best[locked])
                assert locked.sum() == 24
            add(name, best, revised)
        if key == "aligned":
            with np.load(CACHE / "binary_vote_aligned.npz") as z, np.load(CACHE / "aligned.npz") as a:
                equal(z["ids"][q], ids[q])
                equal(a["ids"][q], ids[q])
                checks.append(np.stack((old, s[-1], a["global_pair"][q], a["regional"][q], *z["tree"][:, q])))
        elif key == "matched":
            with np.load(CACHE / ("same_vote_" + tag + ".npz")) as z:
                equal(z["ids"], ids[q])
                checks.append(np.stack((old, s[-1], *z["raw"][:2], *z["tree"])))
    q = np.concatenate(rows)
    f = np.concatenate(folds)
    assert len(q) == len(np.unique(q)) == dict(test=4277, aligned=8693, matched=8532)[key]
    out = dict(rows=len(q), peak_mib=max(peaks))
    for name, bank in pairs.items():
        a, b = np.column_stack(bank)
        diff = (a >= 0.5) != (b >= 0.5)
        if key == "test":
            out[name] = dict(
                changed=int(diff.sum()),
                up=int(np.sum(diff & (b >= 0.5))),
                per_cell=np.bincount(cell[q][diff], minlength=6).tolist(),
            )
            print(key, name, out[name], flush=True)
            continue
        r = booking3_eval.summary(y[q], g[q], f, a, b)
        c = out[name] = {k: r[k] for k in ("fixed", "harmed", "net", "by_fold", "correct", "log_gain")}
        c["interval"] = r["orders"]["interval"]
        print(key, name, r["net"], r["by_fold"], r["log_gain"], c["interval"], flush=True)
        if name == "native":
            # Define common errors only after prediction and only for scoring.
            votes = np.column_stack(checks) >= 0.5
            wrong = (votes != y[q]).all(0)
            right = (votes == y[q]).all(0)
            c["common"] = dict(
                errors=int(wrong.sum()),
                rescued=int((wrong & diff).sum()),
                all_correct=int(right.sum()),
                lost=int((right & diff).sum()),
            )
            c["common"]["errors_per_cell"] = np.bincount(cell[q][wrong], minlength=6).tolist()
            c["common"]["rescued_per_cell"] = np.bincount(cell[q][wrong & diff], minlength=6).tolist()
            c["common"]["lost_per_cell"] = np.bincount(cell[q][right & diff], minlength=6).tolist()
            assert np.sum(wrong & diff) == np.sum(wrong & ((b >= 0.5) == y[q]))
    return out


def report(shift):
    import json
    from experiments.local_d14.roster_contrasts import REPORT

    result = dict(
        protocol="3c36523",
        reference="59849904",
        shifted=shift,
        limits="Reused development outcomes. Matched proxies use 8532 passengers. The exact voting ensemble is only available on test.",
        common="Original regional-cell 15 fields, food_density, double-seed global, regional, compact and budget trees. Scoring only.",
        panels={k: evaluate(k, shift) for k in ("aligned", "matched", "test")},
    )
    path = REPORT / ("donor_lane_shift.json" if shift else "donor_lane.json")
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", nargs="+", choices=TAGS)
    parser.add_argument("--shift", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.fit:
            worker(args.fit, args.shift)
        else:
            report(args.shift)
