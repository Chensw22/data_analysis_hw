"""Count fresh outcome votes on previously unanimous passengers with paid receipts."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.budget_edge_density_d05 import evaluate as edge
from experiments.receipt_rank_context_d05 import evaluate as rank
from experiments.receipt_conditional_joint_d05 import evaluate as conditional
from experiments.discrete_basket_likelihood_d05 import evaluate as integer
from experiments.discrete_basket_likelihood_d05 import joint_mass, primitive_prior, lattice
from experiments.primitive_receipt_coordinates_d05 import evaluate as axes, share_readout
from experiments.solo_domain_transport_d05.coverage import remaining as previous
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prior, held, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    data = edge.roster(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, reserved = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    prob = {}
    families = {}
    supported = {}
    denominators, amounts = [], []
    for fold in range(5):
        tag = f"fold{fold}"
        t, q = np.flatnonzero(~reserved & (folds != fold)), np.flatnonzero(known & (folds == fold))

        def store(name, ix, values, scope):
            pos = np.searchsorted(rows, ix)
            np.testing.assert_array_equal(rows[pos], ix)
            arr = prob.setdefault(name, np.full(len(rows), np.nan))
            supported[name] = scope
            assert np.isnan(arr[pos]).all() and ((values >= 0) & (values <= 1)).all()
            arr[pos] = values

        for family, kinds, reader in (
            ("edge", ("budget", "allocation"), edge.read),
            ("context", ("budget", "allocation"), rank.read),
            ("joint", ("joint",), conditional.read),
            ("integer", ("integer_baskets", "multipliers"), integer.read),
            ("integer", ("lattice",), lattice.read),
            ("integer", ("joint_mass",), joint_mass.read),
            ("integer", ("primitive_prior",), primitive_prior.read),
            ("axes", ("primitive",), axes.read),
            ("axes", ("sharing",), share_readout.read),
        ):
            for kind in kinds:
                ix, a, b, _, _ = reader(tag, kind, data, ids, y, t, q)
                scope = 2 if kind in ("budget", "primitive", "sharing") else 3
                for arm, base in enumerate(a):
                    store(f"{family}_{kind}_base_{arm}", ix, base, scope)
                    for method, values in enumerate(b[:, arm]):
                        key = f"{family}_{kind}_{method}_{arm}"
                        store(key, ix, values, scope)
                        if arm == method == 0:
                            families[key] = family

        for kind, scope in (("budget", 2), ("allocation", 3)):
            ix = q[data[scope][q]]
            with np.load(rank.OUT / f"{tag}_{kind}.npz") as z:
                raw = z["joint"].reshape(2, len(ix), 2, 4)
                band = z["bins"][-len(ix) :]
                picked = np.take_along_axis(raw, band[None, :, None, None], axis=3)[..., 0]
                for j in range(2):
                    for name, values in (
                        ("joint_marginal", raw[j, :, 1].sum(1)),
                        ("conditional", picked[j, :, 1] / picked[j].sum(1)),
                    ):
                        store(f"context_{kind}_{name}_{j}", ix, values, scope)
        mixed = q[data[3][q]]
        paid = q[data[2][q]]
        for src, suffix, key, ix, scope in (
            (conditional.OUT, "", "binary", mixed, 3),
            *(
                (integer.OUT, s, "head", mixed, 3)
                for s in ("", "_shuffled", "_multipliers", "_multipliers_shuffled")
            ),
            *((axes.OUT, s, "p", paid, 2) for s in ("_tree", "_context")),
            *((axes.OUT, "_sharing", k, paid, 2) for k in ("independent", "pooled")),
        ):
            with np.load(src / f"{tag}{suffix}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[ix])
                for j, values in enumerate(z[key].reshape(-1, len(ix))):
                    store(f"{src.name}{suffix}_{key}_{j}", ix, values, scope)
        with np.load(integer.OUT / f"{tag}_parameters.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[mixed])
            denominators.append(z["denom"])
            amounts.append(z["integer"])
    changed = {}
    for name, p in prob.items():
        np.testing.assert_array_equal(np.isfinite(p), data[supported[name]][rows])
        changed[name] = np.isfinite(p) & ((p >= 0.5) != vote)
    dissent = np.logical_or.reduce(list(changed.values()))
    fam = {
        f: np.logical_or.reduce([changed[k] for k, v in families.items() if v == f])
        for f in sorted(set(families.values()))
    }
    votes = np.sum(list(fam.values()), axis=0)
    wrong = vote != y[rows]

    def count(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    left = eligible & ~dissent
    _, booking, size = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = size[booking[rows]] == 1
    den, amt = map(np.concatenate, (denominators, amounts))
    assert (amt % den == 0).all() and len(den) == data[3][rows].sum()
    rep = dict(
        prior_errors=prior["remaining"],
        paid=int(data[2][rows].sum()),
        mixed=len(den),
        native_forecasts=len(prob),
        any_native=count(dissent),
        primary=count(votes > 0),
        two_primary_families=count(votes >= 2),
        primary_families={k: count(v) for k, v in fam.items()},
        remaining=int((left & wrong).sum()),
        remaining_solo=int((left & wrong & solo).sum()),
        remaining_paid=int((left & wrong & data[2][rows]).sum()),
        remaining_earth_paid=int((left & wrong & data[2][rows] & data[4][rows]).sum()),
        lattice_support=dict(
            denominator_above_one=(den > 1).sum(0).tolist(),
            both_above_one=int((den > 1).all(1).sum()),
            smallest_feasible_value=(den == amt).sum(0).tolist(),
        ),
        heads={k: count(v) for k, v in changed.items()},
    )
    assert rep["prior_errors"] == rep["remaining"] + rep["any_native"]["fixed"]
    return rep, held, vote, left


if __name__ == "__main__":
    rep, *_ = remaining()
    (edge.REPORT / "coverage.json").write_text(json.dumps(rep, indent=2) + "\n")
    print({k: v for k, v in rep.items() if k != "heads"})
