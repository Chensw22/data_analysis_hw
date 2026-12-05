"""Fit direct and independently factored moments for three observable training bits."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.booking_subset_energy_d05.design import inputs
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "teacher_vote_interaction_d05"
REPORT = ROOT / "reports" / OUT.name
VOTES = ART / "view_disagreement_codes_d05"
BITS = 1 << np.arange(3)
STATES = (np.arange(8)[:, None] & BITS) > 0
SIGNS = 1 - 2 * ((STATES.astype(int) @ STATES.T.astype(int)) % 2)


def calculate(x, training, y, q, classes):
    model = CatBoostClassifier(
        iterations=280,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=5,
        random_seed=654,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x[training], y)
    out = np.zeros((len(q), classes))
    out[:, model.classes_.astype(int)] = model.predict_proba(x[q])
    return out


def run(tag, ids, y, x, home):
    src = VOTES / f"{tag}_teachers.npz"
    with np.load(src) as z:
        t, q = z["t"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[np.r_[t, q]])
        np.testing.assert_array_equal(z["labels"], y[t])
        prob = z["prob"]
    path = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if path.exists():
        with np.load(path) as z:
            assert z["source"].item() == sha256(src) and z["protocol"].item() == proto
        return
    real = (prob[1:, : len(t)].T >= 0.5).astype(int)
    fake = real.copy()
    rng = np.random.default_rng(945)
    cells = pd.DataFrame(dict(y=y[t], home=home[t], full=prob[0, : len(t)] >= 0.5))
    for idx in cells.groupby(list(cells), sort=True).indices.values():
        fake[idx] = real[rng.permutation(idx)]
    moments = []
    direct = []
    for v in (real, fake):
        target = np.column_stack([y[t], v]).astype(int)
        direct.append(calculate(x, t, target @ BITS, q, 8))
        ms = np.zeros((len(q), 8))
        freq = np.zeros(8, int)
        ms[:, 0] = 1
        freq[0] = 1
        for a, b in ((0, 1), (0, 2), (1, 2)):
            labels = target[:, a] + 2 * target[:, b]
            p = calculate(x, t, labels, q, 4)
            bits = (np.arange(4)[:, None] & (1 << np.arange(2))) > 0
            values = (bits[:, 0], bits[:, 1], bits[:, 0] ^ bits[:, 1])
            for k, bit in zip((1 << a, 1 << b, (1 << a) + (1 << b)), values, strict=True):
                ms[:, k] += 1 - 2 * p[:, bit].sum(1)
                freq[k] += 1
        parity = target.sum(1) % 2
        ms[:, 7] = 1 - 2 * calculate(x, t, parity, q, 2)[:, 1]
        freq[7] = 1
        np.testing.assert_array_equal(freq, [1, 2, 2, 1, 2, 1, 1, 1])
        moments.append(ms / freq)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        query_votes=prob[1:, len(t) :].T >= 0.5,
        training_votes=[real, fake],
        direct=direct,
        moments=moments,
        source=sha256(src),
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    reg, cats, _, fees = inputs(ids)
    raw = np.nan_to_num(fees)
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    x = np.column_stack(
        [
            reg,
            np.log1p(raw),
            np.isnan(fees),
            raw / np.maximum(1, raw.sum(1, keepdims=True)),
            np.log1p(raw.sum(1)),
            n[g],
        ]
    )
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag, ids, y, x, cats[:, 0])
