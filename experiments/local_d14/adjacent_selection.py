"""Re-select a cabin feature using only inner residuals, with fixed and hindsight comparators."""

import json
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.local_d14 import adjacent_party, adjacent_solo, receipt_union
from experiments.local_d14.roster_contrasts import CACHE, FEES, REPORT, compare, odds, paired, profiles

SCOPES = ("solo", "party")
TAGS = {
    "aligned": "fresh",
    "third": "third",
    "block": "block",
    "repeat": "repeat",
    "macro": "macro",
    "legacy": "fold",
}
PENALTY = 16


def library(x, g, *, payer_check=False):
    deck = x.Deck.notna().to_numpy() if payer_check else x.Deck.eq("G").fillna(False).to_numpy(bool)
    side = x.Side.fillna("?").to_numpy()
    single = np.bincount(g)[g] == 1
    age = x.Age.to_numpy(float)
    paid = x[FEES].fillna(0).to_numpy().sum(1) > 0
    target = deck & (paid if payer_check else profiles(x, g)[0] == 4)
    pos = x.CabinNumber.to_numpy(float)
    assert np.isin(side[deck], ["P", "S"]).all()
    width = int(pos[deck].max()) + 16
    slot = np.full(len(g), -1)
    lanes, code = np.unique(x.Deck.to_numpy()[deck] + side[deck], return_inverse=True)
    slot[deck] = 7 + pos[deck].astype(int) + width * code
    assert len(np.unique(slot[deck])) == len(np.unique(np.c_[slot[deck], g[deck]], axis=0))

    def counts(rows):
        return np.bincount(slot[deck & rows], minlength=len(lanes) * width)

    party = counts(~single)
    banks = {
        "zero": counts(single & ~paid),
        "paid": counts(single & paid),
        "multi": (party >= 1).astype(int),
        "crowd": (party >= 2).astype(int) - (party == 1),
    }
    features = {}
    rows = np.flatnonzero(target)
    index = slot[rows]
    for name, a in banks.items():
        for gap in range(1, 7):
            prev, following = a[index - gap], a[index + gap]
            level = prev + following
            modes = dict(
                level=level - (name != "crowd"),
                difference=prev - following,
                next=a[index - gap - 1] + a[index + gap + 1] - level,
            )
            for mode, z in modes.items():
                for s in ("both", "P", "S"):
                    for minimum in (None, 13, 18):
                        v = z.copy()
                        if s != "both":
                            v[side[rows] != s] = 0
                        if minimum is not None:
                            v[~(age[rows] >= minimum)] = 0
                        features[f"{name}_{gap}_{mode}_{s}_{minimum}"] = v
    names = list(features)
    design = np.stack(list(features.values())).astype(float)
    assert len(design) == 648
    if payer_check:
        # Only the newly selected rules and hindsight are reported for payers.
        return {"paid": (rows, design, 0)}, names
    result = {}
    for scope, mask, chosen, z in (
        ("solo", single, "zero_1_level_P_18", -adjacent_solo.field(x, g)[0]),
        ("party", ~single, "crowd_1_next_both_13", adjacent_party.field(x, g)),
    ):
        keep = mask[rows]
        use = rows[keep]
        field = design[:, keep]
        idx = names.index(chosen)
        np.testing.assert_array_equal(field[idx], z[use])
        assert np.count_nonzero(z) == np.count_nonzero(field[idx])
        result[scope] = (use, field, idx)
    return result, names


def select(g, y, base, folds, scope, names):
    use, v, fixed = scope
    n = len(y)
    ix = np.full(len(g), -1, int)
    ix[use] = np.arange(len(use))
    active = use[(use < n)]
    active = active[np.isfinite(base[active])]
    delta = np.zeros((3, n))
    delta[:, ~np.isfinite(base)] = np.nan
    screened = np.zeros_like(v)
    seen = np.zeros(n, bool)
    training = []
    for t, q, d, w in folds:
        assert not np.intersect1d(g[t], g[q]).size and not seen[q].any()
        seen[q] = True
        train = ix[t] >= 0
        rows = q[ix[q] >= 0]
        a = v[:, ix[t[train]]]
        grad = a @ d[train]
        info = (a**2) @ w[train]
        slopes = grad / (PENALTY + info)
        evidence = 0.5 * (slopes * grad - np.log1p(info / PENALTY))
        best = int(evidence.argmax())
        probability = softmax(np.r_[np.log(len(v)), evidence])
        part = slopes[:, None] * v[:, ix[rows]]
        screened[:, ix[rows]] = part
        delta[:, rows] = np.vstack((part[fixed], part[best], probability[1:] @ part))
        training.append(
            dict(
                winner=names[best],
                fixed_rank=int(1 + (evidence > evidence[fixed]).sum()),
                fixed_weight=round(float(probability[fixed + 1]), 5),
                null_weight=round(float(probability[0]), 5),
            )
        )
    np.testing.assert_array_equal(seen, np.isfinite(base))
    # Reveal the outer labels only after all selections are done.
    scores = odds(base[active])[None] + screened[:, ix[active]]
    correct = ((scores >= 0) == y[active]).sum(1)
    oracle = int(np.argmax(correct))
    optimistic = np.zeros(n)
    optimistic[~seen] = np.nan
    optimistic[active] = screened[oracle, ix[active]]
    return dict(zip(["fixed", "winner", "average", "hindsight"], [*delta, optimistic], strict=True)), dict(
        folds=training, chosen=names[fixed], hindsight=names[oracle]
    )


def summarize(y, g, b, d, folds):
    row = compare(y, b, d, np.flatnonzero(np.isfinite(b)))
    row["by_fold"] = [compare(y, b, d, q)["net"] for t, q, _, _ in folds]
    assert sum(row["by_fold"]) == row["net"]
    row["order_interval"] = paired(g, y, b, d)["interval"]
    return row


def run():
    x, y, g, ids, refs, _, blocks = adjacent_solo.load()
    base = receipt_union.references(ids, y, g, refs)
    groups, names = library(x, g)
    payers, labels = library(x, g, payer_check=True)
    assert names == labels
    with np.load(CACHE / "adjacent_party.npz") as cached:
        np.testing.assert_array_equal(cached["ids"], ids)
        payer_base = {k: cached[k][: len(y)] for k in TAGS if k != "legacy"}
    payer_base["legacy"] = base["legacy"]
    out = dict(
        method="Two independent 648-rule grids specified at 84a83d9. Fixed replays previously selected rules. Winner maximizes approximate log marginal likelihood on inner OOF residuals. Average assigns half the prior mass to no correction. Hindsight picks maximum outer-fold net after pooling, for bias assessment only.",
        limits="Existing labeled passengers were reused to choose the grid and the earlier fixed pair. Transductive features use all unlabeled cabins. The historical reference misses 161 labels and has calibration dependencies. No model selected for deployment.",
        penalty=PENALTY,
        validation={},
        extension="Post hoc check on all paying passengers with known cabins. Single 648-rule grid across decks. Adjacent_party reference except historical legacy. No fixed rule.",
        payers={},
    )
    for key, tag in TAGS.items():
        b = base[key]
        folds = [(t, q, d, w) for name, t, q, d, w in blocks if name == tag]
        evidence = {}
        changes = []
        for s in SCOPES:
            part, events = select(g, y, b, folds, groups[s], names)
            events["validation"] = {k: summarize(y, g, b, d, folds) for k, d in part.items()}
            evidence[s] = events
            changes.append(part)
        joint = {k: summarize(y, g, b, changes[0][k] + changes[1][k], folds) for k in changes[0]}
        for k, v in joint.items():
            assert v["net"] == sum(evidence[s]["validation"][k]["net"] for s in SCOPES)
        out["validation"][key] = dict(**evidence, joint=joint)
        p = payer_base[key]
        extra, _ = select(g, y, p, folds, payers["paid"], names)
        out["payers"][key] = {k: summarize(y, g, p, d, folds) for k, d in extra.items() if k != "fixed"}
        print(
            key,
            {k: (v["net"], v["log_gain"]) for k, v in joint.items()},
            [[r["fixed_rank"] for r in evidence[s]["folds"]] for s in SCOPES],
            flush=True,
        )
    (REPORT / "adjacent_selection.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
