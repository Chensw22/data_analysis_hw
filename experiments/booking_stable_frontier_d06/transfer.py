"""Apply only changes to the second partition's reference as new votes on the scored reference."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.booking_stable_frontier_d06.run import (
    OUT,
    REPORT,
    load_members,
    get_rows,
    apply,
    fit,
    metrics,
)
from kaggle_workflow import sha256


def run():
    ids, y, members, known, late = load_members()
    center = members.mean(0)[: len(y)]
    previous = json.loads((REPORT / "results.json").read_text())
    moves = np.zeros((2, 2, len(y)), bool)
    native = np.full(len(y), np.nan)
    inputs, confirmations = {}, []
    for k in range(5):
        tag = f"alt{k}"
        path = OUT / f"{tag}.npz"
        inputs[tag] = sha256(path)
        assert inputs[tag] == previous["repartitioned"]["folds"][tag]["sha256"]
        with np.load(path) as z:
            q, p, pair, baseline = [z[f] for f in ("q", "ref", "pair", "moved")]
            np.testing.assert_array_equal(z["ids"], ids[q])
            for j in range(3):
                m = z["fold"] == j
                np.testing.assert_array_equal(
                    baseline[:, m], apply(z["frontier"][j], p[m], pair[m])
                )
        native[q] = p
        moves[0][:, q] = baseline
        g = ids[q].astype("U4")
        splitter = GroupKFold(3, shuffle=True, random_state=10517 + k)
        frontiers = []
        for j, (tr, val) in enumerate(splitter.split(q, groups=g)):
            assert not np.isin(g[tr], g[val]).any()
            h, _ = fit(
                p[tr],
                pair[tr],
                y[q[tr]],
                np.unique(g[tr], return_inverse=True)[1],
                9597 + 73 * k + j,
            )
            moves[1][:, q[val]] = apply(h, p[val], pair[val])
            frontiers.append(h)
        confirmations.append(frontiers)
    assert np.isfinite(native).all()
    changed = moves != (native >= 0.5)
    voted = np.where(changed, moves, center >= 0.5)
    report = dict(
        protocol=sha256(REPORT / "cross_partition_protocol.json"), inputs=inputs
    )
    fits = []
    for seed, labels, active in zip(
        ("original", "new_seed"), voted, changed, strict=True
    ):
        rec = {}
        for name, rows in [
            ("overall", np.flatnonzero(known)),
            ("later", np.flatnonzero(late)),
            *((f"original_fold{k}", get_rows(f"fold{k}")[1]) for k in range(5)),
        ]:
            rec[name] = metrics(y[rows], center[rows], labels[:, rows])
            rec[name]["votes_cast_by_alternate"] = active[:, rows].sum(1).tolist()
        a = rec["overall"]
        eligible = (
            a["real"]["net"] > max(0, a["sham"]["net"])
            and rec["later"]["real"]["net"] >= 0
            and sum(rec[f"original_fold{k}"]["real"]["fixed"] > 0 for k in range(5))
            >= 2
        )
        report[seed] = rec
        fits.append(eligible)
    packet = OUT / "cross_partition.npz"
    np.savez_compressed(
        packet,
        ids=ids[: len(y)],
        known=known,
        late=late,
        native=native,
        decisions=moves,
        center=center,
        transfer=voted,
        second_frontiers=confirmations,
    )
    report["packet_sha256"] = sha256(packet)
    report["eligible"] = all(fits)
    (REPORT / "cross_partition.json").write_text(json.dumps(report, indent=2) + "\n")
    for s in ("original", "new_seed"):
        print(s, report[s]["overall"], report[s]["later"], flush=True)
    print("eligible", report["eligible"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
