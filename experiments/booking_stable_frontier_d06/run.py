"""Select whole-booking-deletion-stable passenger decisions on genuine held model scores."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.booking_stable_frontier_d06.closure import (
    Grid,
    EDGES,
    WIDTH,
    prior,
    certify,
    codes,
    verify,
)
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.lightpfn_d02.foundation_committee import source_probabilities
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/booking_stable_frontier_d06"
REPORT = ROOT / "reports" / OUT.name
SMALL = Grid((len(EDGES) + 1,))
FULL = Grid((len(EDGES) + 1, WIDTH, WIDTH))


def load(tag, ids, y, center, causilo):
    t, q = get_rows(tag)
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    if tag.startswith("alt"):
        folder = ROOT / "artifacts/independent_booking_partition_d05"
        path = folder / f"fold{tag[-1]}.npz"
        extra = folder / f"fold{tag[-1]}_context_reference.npz"
        with np.load(path) as a, np.load(extra) as b:
            np.testing.assert_array_equal(a["ids"], ids[q])
            np.testing.assert_array_equal(a["labels"], y[t])
            np.testing.assert_array_equal(b["ids"], ids[q])
            pair = np.column_stack((a["tree"], b["causal"]))
        parent = references(tag, ids, y, center)["four_model"]
        source = [sha256(path), sha256(extra)]
    else:
        path = ROOT / "artifacts/booking_surname_origin_d05" / f"{tag}_refit_tree.npz"
        with np.load(path) as a:
            for k, v in (("ids", ids[q]), ("t", t), ("q", q), ("labels", y[t])):
                np.testing.assert_array_equal(a[k], v)
            pair = np.column_stack((a["p"][0, 0], causilo[q]))
        parent = center[q]
        source = [sha256(path)]
    assert (
        np.isfinite(parent).all()
        and np.isfinite(pair).all()
        and ((pair >= 0) & (pair <= 1)).all()
    )
    return q, parent, pair, source


def fit(p, pair, y, g, seed):
    big, small = codes(p, pair)
    base, _ = certify(SMALL, prior(False), small, y, g)
    donor = np.arange(len(y))
    rng = np.random.default_rng(seed)
    for v in np.unique(small):
        idx = np.flatnonzero(small == v)
        donor[idx] = rng.permutation(idx)
    sham, same = codes(p, pair[donor])
    np.testing.assert_array_equal(same, small)
    np.testing.assert_array_equal(np.sort(sham), np.sort(big))
    learned = []
    details = []
    for values in (big, sham):
        stable, n = certify(FULL, prior(True), values, y, g)
        # Exclude any proposed class already certified by the one-axis frontier.
        decision = stable & ~np.repeat(base, WIDTH**2, axis=1)
        assert not (decision[0] & decision[1]).any()
        learned.append(decision)
        details.append(
            dict(
                deletions=n,
                force_yes=int(decision[0].sum()),
                force_no=int(decision[1].sum()),
            )
        )
    return np.stack(learned), details


def apply(frontier, parent, pair):
    big, _ = codes(parent, pair)
    baseline = parent >= 0.5
    selected = frontier[:, :, big]
    return np.where(selected[:, 0], True, np.where(selected[:, 1], False, baseline))


def metrics(y, parent, moved):
    before = parent >= 0.5
    return {
        k: dict(
            rows=len(y),
            before=int((before == y).sum()),
            after=int((v == y).sum()),
            fixed=int(((v == y) & (before != y)).sum()),
            harmed=int(((v != y) & (before == y)).sum()),
            net=int((v == y).sum() - (before == y).sum()),
        )
        for k, v in zip(("real", "sham"), moved, strict=True)
    }


def evaluate(prefix, ids, y, center, causal, mask, late):
    parent = np.full(len(y), np.nan)
    moved = np.zeros((2, len(y)), bool)
    fits = []
    groups = np.unique(ids.astype("U4"), return_inverse=True)[1]
    folds = {}
    for k in range(5):
        tag = f"{prefix}{k}"
        q, p, pair, sources = load(tag, ids, y, center, causal)
        parent[q] = p
        splitter = GroupKFold(3, shuffle=True, random_state=8173 + k)
        frontier, per_split = [], []
        split_id = np.full(len(q), -1)
        for j, (tr, val) in enumerate(splitter.split(q, groups=groups[q])):
            assert not np.isin(groups[q[tr]], groups[q[val]]).any()
            h, record = fit(p[tr], pair[tr], y[q[tr]], groups[q[tr]], 2031 + 73 * k + j)
            moved[:, q[val]] = apply(h, p[val], pair[val])
            frontier.append(h)
            split_id[val] = j
            per_split.append(
                dict(calibration=len(tr), validation=len(val), arms=record)
            )
        assert (split_id >= 0).all()
        fits.extend(frontier)
        path = OUT / f"{tag}.npz"
        np.savez_compressed(
            path,
            ids=ids[q],
            q=q,
            ref=p,
            pair=pair,
            fold=split_id,
            frontier=frontier,
            moved=moved[:, q],
            sources=sources,
            protocol=sha256(REPORT / "protocol.json"),
        )
        with np.load(path) as z:
            for j, h in enumerate(z["frontier"]):
                m = z["fold"] == j
                np.testing.assert_array_equal(
                    apply(h, z["ref"][m], z["pair"][m]), z["moved"][:, m]
                )
        folds[tag] = dict(
            splits=per_split, score=metrics(y[q], p, moved[:, q]), sha256=sha256(path)
        )
        print(tag, folds[tag]["score"], flush=True)
    np.testing.assert_array_equal(np.isfinite(parent), mask)
    result = {
        key: metrics(y[m], parent[m], moved[:, m])
        for key, m in (
            ("overall", mask),
            ("later", late),
            ("near_decision", mask & (abs(parent - 0.5) < 0.125)),
        )
    }
    result["folds"] = folds
    return result, fits


def main():
    verify()
    ids, y, members, known, late = load_members()
    center = members.mean(0)
    names, matrix, _ = source_probabilities(ids, y, known)
    causal = expit(matrix[:, names.index("causilo_local")])
    result = dict(
        protocol=sha256(REPORT / "protocol.json"),
        historical_causilo_sha256=sha256(
            ROOT / "artifacts/tabicl_cluster_context_d02/consensus_aligned.npz"
        ),
        full_causilo_sha256=sha256(
            ROOT
            / "artifacts/proposal_rank_first_cluster_consensus/prediction_packet.npz"
        ),
    )
    result["historical"], fits = evaluate("fold", ids, y, center, causal, known, late)
    result["repartitioned"], _ = evaluate(
        "alt", ids, y, center, causal, np.ones_like(known), late
    )

    def passed(m):
        return m["overall"]["real"]["net"] > max(0, m["overall"]["sham"]["net"])

    eligible = (
        passed(result["historical"])
        and passed(result["repartitioned"])
        and result["historical"]["later"]["real"]["net"] >= 0
    )
    result["eligible"] = eligible
    if eligible:
        q, p, pair, source = load("full", ids, y, center, causal)
        decisions = np.stack([apply(h, p, pair)[0] for h in fits])
        winner = decisions.sum(0) > len(fits) / 2
        np.savez_compressed(
            OUT / "full.npz",
            ids=ids[q],
            ref=p,
            pair=pair,
            frontier=np.array(fits)[:, 0],
            winner=winner,
            votes=decisions.sum(0),
            sources=source,
        )
        result["full"] = dict(
            changed=int(np.sum(winner != (p >= 0.5))), sha256=sha256(OUT / "full.npz")
        )
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("eligible", eligible, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
