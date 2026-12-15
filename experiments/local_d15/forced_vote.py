"""Certify when a missing passenger could never have had a positive historical vote after correction."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import historical_gap as hg
from experiments.local_d15.historical_gap import kv, sv, equal, md, fr

PROTOCOL = "f7da63d0"


def lower_rank_change(src, dst, n):
    # Ranks are one plus the sum of pairwise wins, with half credit for a tie.
    def credit(p):
        a = abs(p - 0.5)
        diff = a[:, n:, None] - a[:, None, :]
        return (diff > 0) + 0.5 * (diff == 0)

    v = credit(dst) - credit(src)
    return v[:, :, :n].sum(2) + np.minimum(0, v[:, :, n:]).sum(2)


def certify(x, g, ids, t, labels, q, raw, scores, n, k, down):
    stage = np.stack([scores[key] for key in kv.et.STAGES])
    crossing = down & (stage[1, n:] >= 0.5) & (stage[2, n:] < 0.5)
    audit = dict(down=int(down.sum()), crossing=int(crossing.sum()), certified=0)
    if not crossing.any():
        return crossing, audit
    with np.load(sv.CACHE / f"same_vote_fold{k}.npz") as z:
        equal(z["q"], q[:n])
        equal(z["t"], t)
        equal(z["labels"], labels)
        np.testing.assert_allclose(stage[:, :n], z["stages"], rtol=0, atol=1e-10)
        previous = z["inner"]
    inner = kv.et.calibrate(x, g, ids, t, labels, q, raw)
    np.testing.assert_allclose(inner[:, :, :n], previous, atol=1e-10, rtol=0)
    all_rows = np.concatenate([stage[None], inner])
    src, dst = all_rows[:, 1], all_rows[:, 2]
    ok = (src[:, n:] >= 0.5) & (dst[:, n:] < 0.5) & (lower_rank_change(src, dst, n) > 0)
    locked = down & ok[0] & (ok[1:].sum(0) >= 4)

    def forced(ix):
        f = np.zeros(len(ix), int)
        pred = [
            kv.et.decisions(f, stage[:, ix], inner[:, :, ix], np.full(len(ix), v))[0] for v in (0.01, 0.99)
        ]
        return np.max(pred, axis=0) < 0.5

    together = forced(np.arange(len(q)))[n:]
    alone = np.zeros(len(down), bool)
    for j in np.flatnonzero(crossing):
        alone[j] = forced(np.r_[np.arange(n), j + n])[-1]
    assert not (locked & ~(together & alone)).any()
    audit.update(
        certified=int(locked.sum()),
        alone=int((alone & down).sum()),
        together=int((together & down).sum()),
        max_error=float(np.max(abs(inner[:, :, :n] - previous))),
    )
    print("Late correction", k, audit, flush=True)
    return locked, audit


def recover(*args):
    flag, details = hg.recover(*args, certify=certify)
    prior = json.loads((fr.cv.REPORT / "historical_gap.json").read_text())["replay"]
    for old, row in zip(prior, details, strict=True):
        equal(row["late"]["down"], old["eligible"])
        equal(row["eligible"] + row["late"]["certified"], old["eligible"])
        assert row["potential_harm"] <= old["potential_harm"]
    return flag, details


if __name__ == "__main__":
    with threadpool_limits(1):
        md.run(PROTOCOL, recover, report_name="forced_vote.json")
