"""Fit the missing vote marginal and directly estimated conditional joint for two binary events."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.view_disagreement_codes_d05.worker import OUT, REPORT, inputs, predict
from kaggle_workflow import sha256


def run(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    src = OUT / f"{tag}.npz"
    with np.load(src) as z:
        for k, val in (("t", t), ("q", q), ("s", s), ("labels", y[s]), ("ids", ids[q])):
            np.testing.assert_array_equal(z[k], val)
        v = z["teacher_vote"].astype(int)
        codes = z["codes"]
        held = z["query_code"]
    path = OUT / f"{tag}_moments.npz"
    proto = sha256(REPORT / "moments_protocol.json")
    if path.exists():
        with np.load(path) as z:
            assert z["source"].item() == sha256(src) and z["protocol"].item() == proto
        return
    vote = []
    direct = []
    for r in codes:
        full = v[: len(s)]
        labels = 4 * full + r
        p = np.zeros((len(q), 8))
        p[:, np.unique(labels)] = predict(x.iloc[s], labels, x, q)
        vote.append(p)
        obs = np.zeros(len(x), int)
        obs[s] = r
        obs[q] = held
        xx = x.assign(RegistrationDisagrees=obs & 1, ReceiptDisagrees=obs >> 1)
        # The held teacher decision is withheld from the features and revealed in the decoder.
        label = 2 * y[s].astype(int) + full
        prob = np.zeros((len(q), 4))
        prob[:, np.unique(label)] = predict(xx.iloc[s], label, xx, q)
        direct.append(prob)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        ids=ids[q],
        labels=y[s],
        vote=vote,
        direct=direct,
        source=sha256(src),
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
