"""Fit a fixed-marginal Bernoulli association across neighboring, distinct bookings."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.flanking_cabin_classes_d05.neighbors import lookup
from experiments.bart_receipt_slope_d04.run import data
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "neighbor_outcome_association_d05"
REPORT = ROOT / "reports" / OUT.name


def corner(a, b, log_or):
    theta = np.exp(log_or)
    h = 1 + (theta - 1) * (a + b)
    return 2 * theta * a * b / (h + np.sqrt(h * h - 4 * theta * (theta - 1) * a * b))


def check_table():
    p, q, h = np.meshgrid([0.02, 0.25, 0.55, 0.98], [0.04, 0.36, 0.7, 0.97], [-3.0, -0.3, 0, 0.3, 3.0])
    x = corner(p, q, h)
    np.testing.assert_allclose(x + corner(p, 1 - q, -h), p, atol=1e-12)
    np.testing.assert_allclose(x + corner(1 - p, q, -h), q, atol=1e-12)
    np.testing.assert_allclose(np.log(x * (1 - p - q + x) / ((p - x) * (q - x))), h, atol=1e-10)


def features(roster, p, i, j, observed):
    cabin, home, sleep = roster
    return np.column_stack(
        [
            np.ones(len(i)),
            1 / np.abs(cabin[i] - cabin[j]),
            (home[i] == home[j]) & (home[i] != "?"),
            (sleep[i] == "True") & (sleep[j] == "True"),
            (sleep[i] == "False") & (sleep[j] == "False"),
            1 - np.abs(p[i] - p[observed]),
        ]
    )


def estimate(design, p1, p2, y1, y2, w):
    a = np.where(y1, p1, 1 - p1)
    b = np.where(y2, p2, 1 - p2)
    sign = np.where(y1 == y2, 1.0, -1.0)

    def loss(beta):
        tan = np.tanh(design @ beta / 3)
        prob = corner(a, b, 3 * tan * sign)
        deriv = 1 / (1 / prob + 1 / (1 - a - b + prob) + 1 / (a - prob) + 1 / (b - prob))
        grad = design.T @ (-w * deriv / prob * sign * (1 - tan * tan)) + 4 * beta
        return -w @ np.log(prob) + 2 * (beta @ beta), grad

    model = minimize(
        loss, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "gtol": 1e-6}
    )
    assert model.success, model.message
    return model.x


def fit(tag, x, ids, y, t, q):
    target = np.r_[t, q]
    groups = ids.astype("U4")
    assert not np.intersect1d(groups[t], groups[q]).size
    _, neighbors = lookup(x, ids, y, t, target)
    p = np.full(len(ids), np.nan)
    p[target] = expit(teacher_offset(tag, t, q, ids)).clip(0.001, 0.999)
    cabin = x.CabinNumber.to_numpy(float)
    home, sleep, deck, side = (
        x[c].fillna("?").astype(str).to_numpy(str) for c in ("HomePlanet", "CryoSleep", "Deck", "Side")
    )
    roster = (cabin, home, sleep)
    cells = np.char.add(np.char.add(deck, side), sleep)
    keys = np.unique(groups[t])
    rng = np.random.default_rng(1945)
    keys = rng.permutation(keys)
    left = np.repeat(t, 2)
    right = neighbors[: len(t)].ravel()
    left, right = left[right >= 0], right[right >= 0]
    qt = q[neighbors[len(t) :, 0] >= 0]
    j = neighbors[len(t) :][neighbors[len(t) :, 0] >= 0].ravel()
    i = np.repeat(qt, 2)
    inputs = features(roster, p, i, j, j)
    sign = np.where(y[j] == 1, 1.0, -1.0)
    margin = np.where(y[j] == 1, p[j], 1 - p[j])
    shifts = np.zeros((2, 2, len(q)))
    coef = np.empty((2, 2, inputs.shape[1]))
    edges = []
    for k, part in enumerate(np.array_split(keys, 2)):
        inside = np.isin(groups, part)
        valid = inside[left] & inside[right]
        a, b = left[valid], right[valid]
        shuffled = np.arange(len(ids))
        members = t[inside[t]]
        for cell in np.unique(cells[members]):
            ix = members[cells[members] == cell]
            shuffled[ix] = rng.permutation(ix)
        keep = groups[shuffled[b]] != groups[a]
        a, b = a[keep], b[keep]
        _, inv, counts = np.unique(groups[a], return_inverse=True, return_counts=True)
        weight = 1 / counts[inv]
        assert np.isin(groups[a], part).all()
        edges.append([len(a), len(counts)])
        for arm, d in enumerate((b, shuffled[b])):
            assert np.isin(np.r_[a, b, d], members).all()
            design = features(roster, p, a, b, d)
            beta = estimate(design, p[a], p[d], y[a], y[d], weight)
            coef[arm, k] = beta
            assoc = 3 * np.tanh(inputs @ beta / 3)
            revised = corner(p[i], margin, sign * assoc) / margin
            shifts[arm, k, np.searchsorted(q, qt)] = (odds(revised) - odds(p[i])).reshape(-1, 2).mean(1)
    delta = np.stack([shared_delta(*shifts[arm]) for arm in range(2)])
    before = p[q]
    after = expit(odds(before) + np.concatenate([delta[:, None], shifts], axis=1))
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        q=q,
        t=t,
        ids=ids[q],
        labels=y[t],
        before=before,
        after=after,
        coefficients=coef,
        edges=edges,
        donors=neighbors[len(t) :],
    )
    tmp.replace(OUT / f"{tag}.npz")
    return before, after, edges


def main():
    check_table()
    OUT.mkdir(exist_ok=True)
    ids, y, parent, known, later = load_booking_conformity()
    x, *_ = data(ids)
    x = x.replace("__MISSING__", "?")
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    baseline = np.full(len(y), np.nan)
    native, held = (np.full((2, 3, len(y)), np.nan) for _ in range(2))
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / "protocol.json"),
        folds={},
        training_edges_and_bookings={},
    )
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, edges = fit(f"fold{k}", x, ids, y, t, q)
        baseline[q], native[:, :, q] = a, b
        held[:, :, q] = replay(parent[q], a, b, 0.5, 1e-7)
        report["training_edges_and_bookings"][str(k)] = edges
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for phase, mask in (("overall", known), ("later", later)):
        report[phase] = {
            arm: {
                m: dict(
                    native=comparison(y[mask], baseline[mask], native[i, j, mask]),
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                )
                for j, m in enumerate(("shared", "half_a", "half_b"))
            }
            for i, arm in enumerate(("real", "permuted"))
        }
    real, null = [v["shared"]["transfer"] for v in report["overall"].values()]
    report["full_fit"] = (
        real["net"] > max(0, null["net"])
        and report["later"]["real"]["shared"]["transfer"]["net"] >= 0
        and real["after_log_loss"] < real["before_log_loss"]
    )
    if report["full_fit"]:
        q = np.arange(len(y), len(ids))
        a, b, _ = fit("full", x, ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a, b[0, 0], 0.5, 1e-7)
        report["test_changes"] = int(((parent[q] >= 0.5) != (pred >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a,
            b[0, 0],
            pred,
            report,
            version="rank_first_neighbor_outcome_association",
            weight=0.5,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real["net"], null["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
