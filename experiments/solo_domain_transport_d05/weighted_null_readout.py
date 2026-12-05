"""Compare the genuine, row-shuffled and exactly mass-preserving domain conditions."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.solo_domain_transport_d05.evaluate import OUT, REPORT, read
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def extract(tag, ids, y, t, q, size, cells):
    src = OUT / f"{tag}_condition.npz"
    with np.load(OUT / f"{tag}_weighted_null.npz") as z, np.load(src) as orig:
        for k, v in (
            ("q", q),
            ("t", t),
            ("ids", ids[z["active"]]),
            ("weights", 1 / size[t]),
            ("labels", y[t]),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["source"].item() == sha256(src) and z["protocol"].item() == sha256(
            REPORT / "weighted_null_protocol.json"
        )
        assert z["genuine_error"].max() <= 1e-12
        w, mass = z["weights"], z["mass"]
        raw = z["joint"].reshape(1, -1, 2, 2)
        cond = raw[:, :, 1, 1] / raw[:, :, 1].sum(2)
        marginal = raw[:, :, :, 1].sum(2)
        base = orig["base"]
        a, b, c = (
            odds(z["controlled"]) - odds(base),
            np.log(z["domain"][1] / z["domain"][0]),
            odds(cond[0]) - odds(marginal[0]),
        )
        genuine, row_null = orig["statuses"]
    err = []
    for m in cells.iloc[t].reset_index(drop=True).groupby(list(cells), sort=True).indices.values():
        actual = w[m] @ genuine[m]
        err.append([abs(w[m] @ row_null[m] - actual), abs(mass[m].sum() - actual)])
    largest = np.max(err, axis=0)
    assert largest[1] < 1e-8
    return (
        base,
        expit(odds(base) + shared_delta(shared_delta(a, b), c)),
        dict(
            max_row_null_cell_drift=float(largest[0]),
            max_weight_null_cell_drift=float(largest[1]),
            fractionally_assigned=int(((mass > 0) & (mass < w)).sum()),
        ),
    )


def main():
    ids, y, parent, known, late = load_booking_conformity()
    _, inverse, n = np.unique(ids.astype("U4"), return_counts=True, return_inverse=True)
    size = n[inverse]
    cells = pd.read_csv(
        ROOT / "data/official/train.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep", "Transported"]
    )
    np.testing.assert_array_equal(cells.pop("PassengerId"), ids[: len(y)])
    cells = cells.astype("string").fillna("?")
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores = np.full((3, len(y)), np.nan)
    native = scores.copy()
    before = np.full(len(y), np.nan)
    report = dict(folds={}, reference=59376537, protocol=sha256(REPORT / "weighted_null_protocol.json"))
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, _ = read(f"fold{k}", "condition", ids, y, t, q, size)
        base, clean, d = extract(f"fold{k}", ids, y, t, q, size, cells)
        np.testing.assert_array_equal(base, a)
        vals = np.concatenate([b[0], clean[None]])
        before[ix], native[:, ix] = a, vals
        scores[:, q] = parent[q]
        scores[:, ix] = replay(parent[ix], a, vals, 0.25, 1e-7)
        report["folds"][str(k)] = d
    assert np.array_equal(np.isfinite(scores), np.tile(known, (3, 1)))
    for phase, mask in (("overall", known), ("later", late)):
        s = mask & np.isfinite(before)
        report[phase] = {
            arm: dict(
                transfer=comparison(y[mask], parent[: len(y)][mask], scores[j, mask]),
                native_solo=comparison(y[s], before[s], native[j, s]),
            )
            for j, arm in enumerate(("real", "row_null", "weighted_null"))
        }
    (REPORT / "weighted_null_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print([v["transfer"]["net"] for v in report["overall"].values()], flush=True)


if __name__ == "__main__":
    main()
