"""Use receipt ownership learned in actual families as a feature for individual bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.booking_bill_permanent_d05.law import log_partition
from experiments.booking_bill_permanent_d05.worker import fit, person_y, tensors
from experiments.booking_subset_energy_d05.design import inputs, by_size
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "family_bill_transfer_d05"
REPORT = ROOT / "reports" / OUT.name


def anchors_for(rows, pool, home, total, g):
    donors = []
    matched = []
    for r in rows:
        nearest = pool[np.lexsort((pool, abs(total[pool] - total[r]), home[pool] != home[r]))]
        used = set()
        v = []
        for p in nearest:
            if g[p] not in used:
                v.append(p)
                used.add(g[p])
                if len(v) == 6:
                    break
        assert len(v) == 6
        donors.append(v)
        matched.append((home[v] == home[r]).sum())
    return np.array(donors).reshape(len(rows), 3, 2).transpose(0, 2, 1), matched


def mapped(w, parts, rows, anchors, y):
    participants = np.concatenate(
        [np.broadcast_to(rows[:, None, None], (len(rows), 2, 1)), anchors], axis=2
    ).reshape(-1, 4)
    _, reg, b = tensors(parts, {4: participants})[4]
    assumed = np.zeros_like(participants)
    assumed[:, 1:] = y[participants[:, 1:]]
    out = []
    for c in (0, 1):
        assumed[:, 0] = c
        mat = (person_y(reg, assumed) @ w) @ b.transpose(0, 2, 1)
        z, prob = log_partition(mat, True)
        joint = mat.trace(axis1=-2, axis2=-1) - z
        single = np.log(prob[:, 0, 0])
        out.append(np.stack([joint, single, joint - single], axis=-1))
    delta = (out[1] - out[0]).reshape(len(rows), 2, 3)
    return np.column_stack([delta.mean(1), delta.std(1)])


def binary(x, target, test):
    model = CatBoostClassifier(
        iterations=420,
        depth=5,
        learning_rate=0.045,
        random_seed=441,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    return model.fit(x, target).predict_proba(test)[:, 1]


def run(tag, ids, y, parts):
    reg, cats, _, fees = parts
    g, grp, num = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = num[grp]
    total = np.log1p(fees.sum(1))
    paid = np.isfinite(total) & (total > 0)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
    assert not np.intersect1d(grp[t], grp[q]).size
    s = t[paid[t] & (size[t] == 1)]
    ix = q[paid[q] & (size[q] == 1)]
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["labels"], y[s])
            assert z["protocol"].item() == proto
        return
    travel = t[size[t] > 1]
    homes = cats[:, 0]
    families = np.random.default_rng(821).permutation(np.unique(grp[travel]))
    banks = [travel[np.isin(grp[travel], key)] for key in np.array_split(families, 2)]
    assert not np.intersect1d(grp[banks[0]], grp[banks[1]]).size
    ask = np.r_[s, ix]
    x = np.column_stack(
        [reg[ask], np.log1p(fees[ask]), fees[ask] / fees[ask].sum(1, keepdims=True), total[ask]]
    )
    base = binary(x[: len(s)], y[s], x[len(s) :])
    preds = []
    saved = {}
    for i, train in enumerate(banks):
        tab = tensors(parts, by_size(ids, train, require_complete=True))
        others = banks[1 - i]
        donors, matched = anchors_for(ask, others[paid[others]], homes, total, grp)
        assert not np.isin(donors, np.r_[s, ix, train]).any()
        fake = y.copy()
        rng = np.random.default_rng(447)
        for n, (m, *_) in tab.items():
            fake[m] = np.take_along_axis(y[m], rng.random(m.shape).argsort(axis=1), axis=1)
            np.testing.assert_array_equal(fake[m].sum(1), y[m].sum(1))
        actual = []
        for target in (y, fake):
            w = fit(tab, target, False)
            mapping = mapped(w, parts, ask, donors, y)
            augmented = np.column_stack([x, mapping])
            actual.append(binary(augmented[: len(s)], y[s], augmented[len(s) :]))
        preds.append(actual)
        saved.update(
            {
                f"bank{i}": train,
                f"donors{i}": donors,
                f"anchor_labels{i}": y[donors],
                f"home_matches{i}": matched,
            }
        )
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        active=ix,
        ids=ids[ix],
        labels=y[s],
        base=base,
        models=preds,
        protocol=proto,
        **saved,
    )
    tmp.replace(dest)
    print(tag, len(s), len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, ids, y, parts)
