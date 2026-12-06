from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from model import blocks, predict, count_law, project

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows, teacher
from kaggle_workflow import sha256
from scored_partner_incumbent import load

NAME = "booking_pair_moment_d06"
OUT = ROOT / "artifacts" / NAME
REPORT = ROOT / "reports" / NAME


def run(tag, frame, y, g, ids, parent):
    t, q = get_rows(tag)
    assert not np.isin(g[t], g[q]).any()
    rr, src = teacher(tag, ids, t, q)
    risk = np.full(len(ids), np.nan)
    risk[np.r_[t, q]] = rr
    a, at, _, target, keep, deranged = blocks(frame, y, g, risk, t, True)
    b, local, order, _, _, _ = blocks(frame, None, g, risk, q, False)
    ix = np.full(len(ids), -1, int)
    ix[q] = np.arange(len(q))
    w = 1 / frame.BookingSize.to_numpy()[at[keep]]
    pred = np.stack([predict(a.loc[keep], v[keep], w, b) for v in target])
    priors = np.stack([risk[q], parent[q]])
    out = np.repeat(priors[:, None, :], 3, axis=1)
    count_mass = np.zeros((2, 3, len(order), 9))
    goal = np.zeros((2, 2, len(order)))
    padded = np.full((len(order), 8), -1, int)
    for i, rows in enumerate(order):
        passengers = local[rows]
        loc = ix[passengers]
        assert np.all(loc >= 0) and len(rows) == frame.BookingSize.iloc[passengers[0]]
        padded[i, : len(rows)] = passengers
        for j, p in enumerate(priors[:, loc]):
            pack = count_law(p)
            count_mass[j, 0, i, : len(p) + 1] = pack[0]
            for k, shift in enumerate(pred[:, rows].mean(1)):
                updates, mass, goal[j, k, i] = project(p, shift, pack)
                out[j, k + 1, loc] = updates
                count_mass[j, k + 1, i, : len(mass)] = mass
    tmp = OUT / (tag + ".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=out,
        group_rows=padded,
        mass=count_mass,
        goal=goal,
        delta=pred,
        local=local,
        teachers=src,
        protocol=sha256(REPORT / "protocol.json"),
        n_train_bookings=deranged,
        code=[sha256(Path(__file__)), sha256(Path(__file__).with_name("model.py"))],
    )
    tmp.replace(OUT / (tag + ".npz"))
    print(tag, len(order), len(local), deranged, flush=True)


if __name__ == "__main__":
    frame, y, g, ids = load_manifest()
    current, truth, parent, _, _ = load()
    altids, _, alt, _, _ = load(alternate=True)
    np.testing.assert_array_equal(altids, current)
    np.testing.assert_array_equal(ids, current)
    np.testing.assert_array_equal(y, truth)
    np.testing.assert_array_equal(alt[len(y) :], parent[len(y) :])
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, frame, y, g, ids, alt if tag.startswith("alt") else parent)
