"""Test party and cabin features directly inside a dedicated Earth nonpayer classifier."""

import json
import resource
import sys
import time
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import child_gap, sleep_receipts
from experiments.local_d15 import restored_neighbors as rn, stage_calibration as sc, cabin_transfer as ct
from experiments.local_d15.linear_location import cv, registration

PROTOCOL = "54174c14"
NAMES = ("context", "raw", "party", "odds", "standalone")
SEED = 441


def inputs(x, g, ids):
    assert "Transported" not in x and x.shape[1] == 15
    cell = cv.at.profiles(x, g)[0]
    registered = x.Deck.notna().to_numpy()
    fixed, _ = rn.recover(x, ids)
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(float)
    paid = np.isin(cell, [0, 1, 2, 3])

    def others(a):
        return np.bincount(g, weights=a)[g] - a

    _, space, age, _ = registration(x, g)
    party = x.assign(
        age_band=age.argmax(1),
        starboard_peak=space[:, 0] / 2,
        sleeping_peers=others(sleep),
        paying_peers=others(paid),
        child_age_gap=child_gap.fields(x, g, cell)[0],
        peer_bills=sleep_receipts.fields(x, g)[0],
    )
    density = rn.neighborhoods.solo_fields(fixed, np.where(registered, cell, 5))[0]
    full = party.assign(
        solo=rn.adjacent_solo.field(fixed, g)[0] * registered,
        party_neighbors=rn.adjacent_party.field(fixed, g) * registered,
        solo_four=density[3],
        solo_sixteen=density[15],
    )
    assert full.shape[1] == 25 and not full.iloc[~registered, -4:].to_numpy().any()
    assert np.isfinite(full.iloc[:, 15:].to_numpy()).all()
    return cell, (x, party, full)


def init():
    import torch

    sys.path.insert(0, str(cv.b.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert cv.b.sha256(cv.b.SOURCE / "model.safetensors") == cv.b.WEIGHT


def forecast(data, y, g, i, fold, count):
    out = np.full((3, len(i)), np.nan)
    start = time.monotonic()
    sizes = []
    for k in range(count):
        t = i[fold[i] % count != k]
        q = np.flatnonzero(fold[i] % count == k)
        assert not np.intersect1d(g[t], g[: len(y)][fold % count == k]).size
        assert len(t) + len(q) == 1777 and len(t) <= 2048
        sizes.append([len(t), len(q)])
        for row, table in zip(out, data, strict=True):
            row[q] = cv.b.forecast(table.iloc[t], y[t], table.iloc[i[q]], SEED)[:, 1]
        print(
            count,
            k,
            len(t),
            len(q),
            round(time.monotonic() - start, 1),
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
            flush=True,
        )
    assert ((out > 0) & (out < 1)).all()
    return out, sizes


def compare(out, ref, i):
    a, b, c = out
    tab = np.tile(ref, (len(NAMES), 1))
    tab[:3, i] = 0.75 * ref[i] + 0.25 * np.stack([c, a, b])
    tab[3, i] = expit(logit(ref[i]) + 0.25 * (logit(c) - logit(a)))
    tab[4, i] = c
    np.testing.assert_allclose(tab[0, i] - tab[1, i], 0.25 * (c - a), atol=1e-14, rtol=0)
    return ref, tab


def run():
    init()
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    cell, data = inputs(x, g, ids)
    i = np.flatnonzero(cell[: len(y)] == 4)
    cv.equal([len(i), (cell[len(y) :] == 4).sum()], [1777, 861])
    full, native, counts = [], [], {}
    for count, ref in zip((6, 12), final[1:], strict=True):
        result, sizes = forecast(data, y, g, i, f, count)
        full.append(compare(result, ref, i))
        native.append((result[0], result[[2, 1]]))
        counts[count] = dict(split=sizes, correct=((result >= 0.5) == y[i]).sum(1).tolist())
    stats, ok = ct.summarize(y, g, final, full, cell[: len(y)] < 4, NAMES)
    detail, _ = cv.up.sleep_propensity.assess(y[i], g[i], native, ("context", "party"))
    for r in detail.values():
        r["net_by_split"] = np.subtract(r["fixed"], r["harmed"]).tolist()
    r = detail["context"]
    passed = ok and min(r["net_by_split"] + r["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        fields=list(data[-1]),
        seed=SEED,
        weights=cv.b.WEIGHT,
        counts=counts,
        stats=stats,
        native=detail,
        advance=bool(passed),
        limits="Existing passenger features were developed on these labels. The two partitions reuse orders.",
    )
    (cv.REPORT / "nonpayer_context.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
