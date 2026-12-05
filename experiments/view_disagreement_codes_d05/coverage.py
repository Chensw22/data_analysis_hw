"""Compare held outcome forecasts to still-unanimous passengers from earlier work."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from experiments.booking_subset_energy_d05.coverage import remaining as previous
from experiments.budget_edge_density_d05.evaluate import roster
from experiments.booking_surname_origin_d05 import evaluate as origin, refit_evaluate as refit
from experiments.labeled_anchor_triples_d05 import evaluate as triples
from experiments.name_residual_copula_d05 import evaluate as names
from experiments.teacher_vote_interaction_d05 import evaluate as interaction
from experiments.view_disagreement_codes_d05 import evaluate as views, moments
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prior, held_ids, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held_ids)
    _, group, sizes = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = sizes[group[rows]] == 1
    paid = roster(ids)[2][rows]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, reserved = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    graph = origin.graph()
    active = (graph[5] < 0) & (graph[6] >= 0)
    deviations, scopes = {}, {}
    primary = set()

    def save(label, ask, forecast):
        p = np.asarray(forecast)
        assert p.shape[-1] == len(ask) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        where = np.searchsorted(rows, ask)
        np.testing.assert_array_equal(rows[where], ask)
        for idx in np.ndindex(p.shape[:-1]):
            name = label + "".join(f"_{i}" for i in idx)
            seen = scopes.setdefault(name, np.zeros(len(rows), bool))
            assert not seen[where].any()
            seen[where] = True
            mask = deviations.setdefault(name, np.zeros(len(rows), bool))
            mask[where] = (p[idx] >= 0.5) != vote[where]

    def heads(label, ask, base, p):
        save(label + "_prior", ask, base)
        save(label, ask, p)
        primary.add(label + "_0_0")

    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~reserved & (folds != k)), np.flatnonzero(known & (folds == k))
        args = tag, ids, y, t, q
        for label, reader in (
            ("codes", views.forecast),
            ("moments", moments.forecast),
            ("three_way", interaction.read),
        ):
            base, p, _, _, raw = reader(*args)
            heads(label, q, base, p)
            extra = raw[-2:] if label == "moments" else raw[:2]
            for j, a in enumerate(extra):
                save(f"{label}_raw{j}", q, a)
        # The partial-input teachers are training instruments and are counted separately.
        with np.load(views.OUT / f"{tag}_teachers.npz") as z:
            save("teacher", q, z["prob"][:, len(t) :])
        base, p, extra = triples.read(*args)
        heads("triples", q, base, p)
        for j, a in enumerate(extra):
            save(f"triples_raw{j}", q, a)
        base, p, _, _, raw = names.read(*args)
        heads("name", q, base, p)
        save("name_raw", q, raw)
        base, p, extra = origin.read(*args, graph)
        use = active[q]
        heads("origin", q[use], base[use], p[:, :, use])
        for i, (marg, direct, cond) in enumerate(extra):
            save(f"origin_prior{i}", q[use], marg[:, use])
            for j, h in enumerate((graph[6], graph[7])):
                for m, a in enumerate((direct, cond)):
                    save(f"origin_conditioned{i}_{j}_{m}", q[use], a[np.flatnonzero(use), h[q[use]]])
        base, p, raw = refit.read(*args, graph)
        heads("refit", q, base, p)
        save("refit_raw", q, raw)
    wrong = y[rows] != vote

    def count(mask):
        return dict(fixed=int((mask & eligible & wrong).sum()), harmed=int((mask & eligible & ~wrong).sum()))

    all_votes = np.logical_or.reduce(list(deviations.values()))
    primary_votes = np.stack([deviations[n] for n in sorted(primary)])
    without_teachers = np.logical_or.reduce(
        [a for n, a in deviations.items() if not n.startswith("teacher_")]
    )
    left = eligible & ~all_votes
    report = dict(
        prior=prior["remaining"],
        native_forecasts=len(deviations),
        any_native=count(all_votes),
        excluding_input_teachers=count(without_teachers),
        primary=count(primary_votes.any(0)),
        two_primary_families=count(primary_votes.sum(0) >= 2),
        primary_families={n: count(deviations[n]) for n in sorted(primary)},
        remaining=int((left & wrong).sum()),
        remaining_solo=int((left & wrong & solo).sum()),
        remaining_paid_solo=int((left & wrong & solo & paid).sum()),
        scopes={n: int(v.sum()) for n, v in scopes.items()},
        heads={n: count(v) for n, v in deviations.items()},
    )
    assert report["prior"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held_ids, vote, left


if __name__ == "__main__":
    report, *_ = remaining()
    (views.REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in ("scopes", "heads")})
