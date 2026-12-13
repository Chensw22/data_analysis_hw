"""Repeat the inner booking splits, refitting both reference and candidate."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.support_d14.run import panels, strata, learn
from experiments.manifest_d14.run import relations, design, estimate
from experiments.local_d14.evaluate import setup, OUT, SEEDS, inputs


def reassign():
    s = setup()
    ids, groups, y, current, held, views, anchors, gates = s
    n = len(y)
    original = inputs(s)
    bank = panels(s)
    info = strata(ids)
    rels = relations(ids, groups)
    parts = {tag: design(tag, s, rels) for tag in views}
    for seed in (None, *SEEDS):
        split = (
            None
            if seed is None
            else np.random.default_rng(seed).integers(0, 4, size=groups.max() + 1)[groups]
        )
        cal = {}
        for key, method in [("ref", "control"), ("local", "level_local")]:
            models = [learn(s, bank, info, arm, method, split) for arm in ("earth", "zero")]
            cal[key] = {p: sum(m[p] for m in models) for p in anchors}
        for key, method, w, gate, scale in [
            ("party", "signed", 0, "zero", 0.5),
            ("share", "spend", 2, "pay", 1.0),
        ]:
            raw = estimate(parts, method, w, s, seed=seed)
            cal[key] = {p: v * gates[gate] * scale for p, v in raw.items()}
        for pref in anchors:
            cal["local"][pref] -= cal["ref"][pref]
            for k in cal:
                target = (
                    original[k]
                    if k != "ref"
                    else {pref: np.where(anchors[pref][2], 0.0, np.nan), "delta": 0.0}
                )
                if seed is None:
                    np.testing.assert_allclose(cal[k][pref][:n], target[pref], atol=1e-7, rtol=0)
                if pref == "fold":
                    np.testing.assert_allclose(cal[k][pref][n:], target["delta"], atol=1e-7, rtol=0)
        if seed is not None:
            np.savez_compressed(
                OUT / f"cal_{seed}.npz",
                ids=ids[:n],
                **{k + "_" + p: x[p][:n] for k, x in cal.items() for p in anchors},
            )
        print("refit", seed, flush=True)


def stress(s, primary, shifts):
    """Vary inner bookings and tree seeds, then cross the four new values of each."""
    from scipy.special import expit
    from experiments.local_d14.evaluate import RECIPES, compare, odds

    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    results = {k: {} for k in RECIPES}
    for pref, base in [("fold", primary[:n]), ("alt", anchors["alt"][1][:n])]:
        q = np.flatnonzero(anchors[pref][2])
        trees = []
        for seed in SEEDS:
            with np.load(OUT / f"bills_{seed}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                c, r = z[pref].T
                trees.append(c + r)
                for name, change in (("censor", c), ("retail", r), ("bills", c + r)):
                    results[name].setdefault("tree_" + pref, []).append(compare(y, base, change, q)["net"])
        for seed in SEEDS:
            with np.load(OUT / f"cal_{seed}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[:n])
                adj = expit(odds(base) + z["ref_" + pref])
                new = {k: z[k + "_" + pref] for k in ("party", "share", "local")}
            for name, parts in RECIPES.items():
                change = sum(new.get(k, shifts[k][pref]) for k in parts)
                results[name].setdefault("reassign_" + pref, []).append(compare(y, adj, change, q)["net"])
            for name in ("bills", "complement", "stack"):
                other = sum(new[k] for k in RECIPES[name] if k not in ("censor", "retail"))
                net = [compare(y, adj, d + other, q)["net"] for d in trees]
                results[name].setdefault("cross_" + pref, []).append(net)
    return results


if __name__ == "__main__":
    with threadpool_limits(1):
        reassign()
