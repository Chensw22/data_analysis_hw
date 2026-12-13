"""Compare the full and leave-one-booking-fold-out regional predictions on test.

Hold the incumbent and the spatial prediction fixed. Vary only Causilo's
training pool and clustering. This measures sensitivity, not test accuracy.
"""

import json
import numpy as np
from online_iteration_d11 import replay
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import ART, REPORT, odds, sha256
from experiments.zone_d14.regional import load_manifest, cluster, WEIGHTS, CACHED
from experiments.zone_d14.paid import OUT, masks
from experiments.zone_d14.run import graph

TEST = OUT / "test"


def reroute():
    assert sha256(WEIGHTS) == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    x, y, g, ids = load_manifest()
    TEST.mkdir(exist_ok=True)
    q = np.arange(len(y), len(ids))
    forecasts = []
    held = []
    for k in range(4):
        with np.load(OUT / f"fold{k}.npz") as z:
            t, h = z["t"], z["q"]
            np.testing.assert_array_equal(ids[h], z["ids"])
        assert not np.intersect1d(g[t], g[np.r_[q, h]]).size
        held.append(h)
        forecasts.append(cluster(x, g, t, q, k, out=TEST))
        for c in range(6):
            file = f"regional_{k}_{c}.npz"
            with np.load(TEST / file) as a, np.load(OUT / file) as b:
                np.testing.assert_array_equal(a["train"], b["train"])
                assert np.isin(a["query"], q).all()
        print("test", k, "pool", len(t), flush=True)
    np.testing.assert_array_equal(np.sort(np.concatenate(held)), np.arange(len(y)))
    return np.stack(forecasts)


def contexts(panel):
    if panel == "alt":
        for k in range(5):
            with np.load(ART / f"independent_booking_partition_d05/fold{k}_context_reference.npz") as z:
                for c, support in enumerate(z["support"]):
                    yield support, z["q"][z["route"] == c]
    elif panel == "replication":
        for k in range(4):
            for c in range(6):
                with np.load(OUT / f"regional_{k}_{c}.npz") as z:
                    yield z["train"], z["query"]
    else:
        tags = ["full"] if panel == "test" else [f"fold{k}" for k in range(5)]
        for tag in tags:
            for c in range(6):
                with np.load(CACHED / f"{tag}_cluster{c}.npz") as z:
                    yield z["train"], z["query"]


def audit():
    _, y, g, ids = load_manifest()
    n = len(y)
    up, down = masks(ids)
    party = graph(ids, g, 0.5)[2]["party"]
    scopes = {"party": party, "up": up, "down": down, "up_after_bills": up}
    assert not np.any(party & (up | down))
    counts = {}
    for panel in ("fold", "alt", "replication", "test"):
        numbers = {k: np.full(len(g), -1) for k in scopes}
        for t, q in contexts(panel):
            assert len(np.unique(t)) == 2048 and t.max() < n and not np.intersect1d(g[t], g[q]).size
            for k, mask in scopes.items():
                assert (numbers[k][q] == -1).all()
                numbers[k][q] = mask[t].sum()
        rows = np.arange(len(g)) < n
        if panel == "fold":
            with np.load(ART / "local_d14/reference.npz") as z:
                rows[:n] = z["known"]
        if panel == "test":
            rows = ~rows
        for values in numbers.values():
            np.testing.assert_array_equal(values >= 0, rows)
        counts[panel] = numbers

    with np.load(ART / "proposal_d14_zone/prediction_packet.npz") as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        parent = odds(z["parent"])
        zone = odds(replay(z)) - parent
        assert np.max(abs(zone[~party[n:]])) < 1e-10
    with np.load(ART / "proposal_d14_bills/prediction_packet.npz") as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        after = odds(replay(z))
    full = np.full(len(ids), np.nan)
    for c in range(6):
        with np.load(CACHED / f"full_cluster{c}.npz") as z:
            full[z["query"]] = odds(z["p"])
    assert np.isfinite(full[n:]).all()

    def decisions(logits):
        gap = logits - parent
        return dict(
            party=party[n:] & ((parent + zone + 0.25 * gap >= 0) != (parent >= 0)),
            up=up[n:] & (parent < 0) & (parent + 0.75 * gap >= 0),
            down=down[n:] & (parent >= 0) & (logits < 0),
            up_after_bills=up[n:] & (after < 0) & (0.25 * after + 0.75 * logits >= 0),
        )

    edits = decisions(full[n:])
    for key, values in dict(regional=edits["party"], paid=edits["up"] | edits["down"]).items():
        with np.load(ART / f"proposal_d14_{key}/prediction_packet.npz") as z:
            np.testing.assert_array_equal(odds(z["parent"]), parent)
            np.testing.assert_array_equal(ids[n:], z["ids"])
            np.testing.assert_array_equal((replay(z) >= 0.5) != (parent >= 0), values)
    with np.load(ART / "proposal_d14_bills_up/prediction_packet.npz") as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        np.testing.assert_array_equal((replay(z) >= 0.5) != (after >= 0), edits["up_after_bills"])
    result = {}
    for k, mask in scopes.items():
        limits = {}
        for panel in ["fold", "alt", "replication"]:
            v = counts[panel][k]
            support = v[(v >= 0) & mask]
            limits[panel] = [int(support.min()), int(support.max())]
        lo = min(v[0] for v in limits.values())
        hi = max(v[1] for v in limits.values())
        test = counts["test"][k][n:]
        outside = (test < lo) | (test > hi)
        result[k] = dict(
            validation_range=limits,
            full_counts=np.unique(test[mask[n:]]).tolist(),
            full_edits=int(edits[k].sum()),
            outside_edits=int((outside & edits[k]).sum()),
        )
        print(k, result[k], flush=True)
    return result, edits, decisions


def run():
    result, edits, decisions = audit()
    refits = reroute()
    by_fold = [decisions(v) for v in refits]
    average = decisions(refits.mean(0))
    for k, origin in edits.items():
        trial = np.stack([r[k] for r in by_fold])
        hit = trial.sum(0)[origin]
        result[k].update(
            retained_per_fit=trial[:, origin].sum(1).tolist(),
            other_changes_per_fit=trial[:, ~origin].sum(1).tolist(),
            retained_by_0_through_4_fits=np.bincount(hit, minlength=5).tolist(),
            retained_by_mean=int(average[k][origin].sum()),
            other_changes_by_mean=int(average[k][~origin].sum()),
        )
        print(k, result[k])
    review = dict(
        reference="59789584",
        method="Refit six regions on the training portion of each of the four booking folds. Keep the incumbent and 05 fixed. Change only the regional term in 07, 09 and 12 and compare on the 4,277 unlabeled test rows. Mean uses log odds.",
        ranges="Min/max in-region subgroup count among 2,048 support passengers, considering regions with at least one query in the subgroup. Outside compares against the envelope of all three validation ranges.",
        limitations="Sensitivity only. The four pools overlap. Cluster assignments and sample size both change. No unseen test outcomes are used or estimated.",
        scopes=result,
        weights_sha256=sha256(WEIGHTS),
    )
    (REPORT / "transfer.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
