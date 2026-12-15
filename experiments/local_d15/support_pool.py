"""Pool held predictions using the actual 2,048-row training sets and a label-free target."""

import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
from experiments.local_d15 import posterior_curve as pc

nr, cv, ps, rb = pc.cw.jc.nr, pc.cv, pc.ps, pc.rb
PROTOCOL = "9a9d768b"
NAMES = ("support", "region", "all_neighbors", "unscaled", "half")


def archives():
    b = cv.b
    return {
        "aligned": b.ROOT / "artifacts/replication_d14",
        "new": b.output_dir(False, False, seed=cv.SEED),
        "block": b.BLOCK_DIR,
        "third": b.DIR,
        "repeat": b.output_dir(False, True),
        "macro": b.output_dir(False, False, macro=True),
        "sixfold": cv.OUT,
        "twelvefold": ps.tw.OUT,
        "fresh": ps.fa.fresh.OUT,
    }


def records(x, g, panels, folds, near):
    """Use labels nowhere in the selection, including the target memberships."""
    assert "Transported" not in x and "Name" not in x
    n = folds.shape[1]
    orders, index, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    tags = folds[:, index]
    cv.equal(tags[:, inv], folds)
    nrids = inv[near]
    present = tags[:, nrids].transpose(1, 2, 0) != folds.T[:, None, :]
    selected = np.zeros_like(present)
    target = np.zeros_like(near, bool)
    fraction = np.empty((n, len(panels)))
    entries = {}
    sha = hashlib.sha256()
    paths = archives()
    for j, key in enumerate((*panels, "target")):
        full = key == "target"
        sets = [(np.arange(n), np.arange(len(g)))] if full else pc.splits(folds[j])
        count = 0
        for k, (t, q) in enumerate(sets):
            if not full:
                assert not np.intersect1d(g[t], g[q]).size
                fraction[q, j] = len(np.unique(g[t])) / (len(orders) - 1)
            distance, route = cv.distances(x, t, q)
            for c in range(6):
                bank = np.sort(t[np.argsort(distance[:, c], kind="stable")[:2048]])
                query = q[route == c]
                if full:
                    path = (
                        cv.b.ROOT / "artifacts" / "causilo_four_member_context_d02" / f"full_cluster{c}.npz"
                    )
                else:
                    path = paths[key] / f"regional_{k}_{c}.npz"
                with np.load(path) as z:
                    cv.equal(bank, z["train"])
                    cv.equal(query[query >= n] if full else query, z["query"])
                    sha.update(z["train"].tobytes())
                    sha.update(z["query"].tobytes())
                query = query[query < n]
                count += len(query)
                rows = np.zeros(len(orders), bool)
                rows[inv[bank]] = True
                if full:
                    target[query] = rows[nrids[query]]
                else:
                    selected[query, :, j] = rows[nrids[query]]
        cv.equal(count, n)
        entries[key] = len(sets) * 6
    assert not (selected & ~present).any()
    base = present / fraction[:, None, :] - 1
    cv.equal(base, nr.coverage(tags, folds, nrids, len(orders) - 1))
    info = dict(
        files=entries,
        sha256=sha.hexdigest(),
        target=target.mean(),
        retained=(selected.sum((0, 1)) / present.sum((0, 1))).tolist(),
        target_miss=(
            (present & target[:, :, None] & ~selected).sum((0, 1))
            / (present & target[:, :, None]).sum((0, 1))
        ).tolist(),
    )
    return (base, selected, target, fraction), info


def matrix(data, i, share):
    base, selected, target, fraction = (a[i] for a in data)
    actual = selected.astype(float) / fraction[:, None, :]
    region = actual - target[:, :, None]

    def gram(X):
        return (X.swapaxes(1, 2) @ X) / X.shape[1]

    G, R = gram(base), gram(region)
    a = share[i, None, None]
    return (
        np.stack(
            [
                G,
                (1 - a) * G + a * R,
                R,
                (1 - a) * G + a * gram(actual - 1),
                (1 - a) * G + a * gram(selected.astype(float) - target[:, :, None]),
                (G + R) / 2,
            ],
            axis=1,
        )
        + np.eye(G.shape[1]) / 12
    )


def independent(data, share, ix):
    base, selected, target, fraction = data
    # Keep individual records for the NNLS check instead of forming any Gram matrix.
    d = base.shape[2]
    reg = np.eye(d) / np.sqrt(12)
    b = np.r_[np.zeros(128), np.full(d, np.sqrt(12))]
    result = []
    for row in ix:
        A = base[row] * np.sqrt((1 - share[row]) / 64)
        B = (selected[row] / fraction[row] - target[row, :, None]) * np.sqrt(share[row] / 64)
        w = nnls(np.vstack([A, B, reg]), b)[0]
        result.append(w / w.sum())
    return np.array(result)


def run():
    args, cell, panels, folds, ref, p, sources, z = pc.current()
    x, y, g, ids = args
    n = len(y)
    active = np.flatnonzero(cell[:n] < 4)
    share = np.where(cell[:n] < 2, 0.25, 0.5)
    near = nr.neighbors(x, g, cell, n)[:n, :64]
    data, info = records(x, g, panels, folds, near)
    print(info, flush=True)
    bank = np.tile(ref[0], (1 + len(NAMES), 1))
    deleted = {}
    errors = []
    d = len(folds)
    keys = [*panels, "related"]
    for key in keys:
        deleted[key] = np.tile(ref[0], (2, 1))
    for start in range(0, len(active), 256):
        ix = active[start : start + 256]
        gram = matrix(data, ix, share)
        W = nr.minimize(gram.reshape(-1, d, d)).reshape(len(ix), -1, d)
        independent_w = independent(data, share, ix)
        errors.append(float(abs(independent_w - W[:, 1]).max()))
        bank[:, ix] = np.einsum("ijk,ki->ji", W, ref[:, ix])
        np.testing.assert_allclose(bank[1, ix], (ref[:, ix].T * independent_w).sum(1), rtol=0, atol=1e-11)
        cv.equal(bank[1, ix] >= 0.5, (ref[:, ix].T * independent_w).sum(1) >= 0.5)
        for j, key in enumerate(keys):
            keep = np.delete(np.arange(d), [1, 6, 7] if j == d else [j])
            q = len(keep)
            small = gram[:, :2][:, :, keep][:, :, :, keep]
            weights = nr.minimize(small.reshape(-1, q, q)).reshape(len(ix), 2, q)
            deleted[key][:, ix] = np.einsum("ijk,ki->ji", weights, ref[keep][:, ix])
    assert max(errors) < 1e-10
    cv.equal(bank[0] >= 0.5, p >= 0.5)
    np.testing.assert_allclose(bank[0], p, rtol=0, atol=1e-11)
    path = rb.ev.ROOT / "data/official/train.csv"
    raw = pd.read_csv(path, usecols=["PassengerId", "Transported"])
    cv.equal(ids[:n], raw.PassengerId)
    cv.equal(y, raw.Transported.to_numpy(int))
    sources["official_training"] = rb.me.sha(path)
    sources["training_rosters"] = info["sha256"]
    # For every decision at which all nine held predictions agree, the pool stays on their side.
    agree = np.all((ref >= 0.5) == (ref[:1] >= 0.5), axis=0)
    assert np.all((bank[:, agree] >= 0.5) == (ref[0, agree] >= 0.5))
    uniform = np.where(cell[:n] < 4, ref.mean(0), ref[0])
    result = dict(
        protocol=PROTOCOL,
        sources=sources,
        panels=panels,
        methods=NAMES,
        selection=info,
        max_weight_error=max(errors),
        active=len(active),
        all_wrong=int((agree & ((p >= 0.5) != y)).sum()),
        limits="Reused order splits. Full-fit cluster membership is an unlabeled target only. No formal model trained for this pool.",
    )
    ok = True
    for title, base in [("original", p), ("uniform", uniform)]:
        part = {k: ps.po.paired(y, slice(None), base, a) for k, a in zip(NAMES, bank[1:], strict=True)}
        print(title, part, flush=True)
        row = dict(scores=part)
        for label, unit in [("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)]:
            row[label] = cv.up.sleep_propensity.assess(y, unit, [(base, bank[1:])], NAMES)[0]
            ok &= min(row[label][NAMES[0]][stat][1] for stat in ("net", "log_gain")) > 0
        result[title] = row
    omission = {key: ps.po.paired(y, slice(None), a, b) for key, (a, b) in deleted.items()}
    by_cell = {str(k): ps.po.paired(y, cell[:n] == k, bank[0], bank[1]) for k in range(4)}
    cv.equal(sum(v["net"] for v in by_cell.values()), result["original"]["scores"][NAMES[0]]["net"])
    ok &= min(v["net"] for v in omission.values()) > 0
    result.update(omit=omission, by_cell=by_cell, selected=bool(ok))
    print("omit", [r["net"] for r in omission.values()], max(errors), ok, flush=True)
    (cv.REPORT / "support_pool.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
