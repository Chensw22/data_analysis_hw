"""Two independent fits on common aligned amounts, conditioned on a retained base decision."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    aligned_regional as ar,
    booking3,
    extra_transfer as extra,
    price_anchors as pa,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import REPORT, profiles

ARMS = ("main", "unaligned", "regional", "anchor", "local")
GROUPS = ("up", "down", "Earth", "Mars", "Europa", "relaxed", "other")
equal = np.testing.assert_array_equal


def prices(fields, g, t, q, labels, n):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    out = np.full((2, n), np.nan)
    for field in fields.values():
        i = field[0]
        a = np.flatnonzero(np.isin(i, t))
        b = np.flatnonzero(np.isin(i, q))
        at = np.searchsorted(t, i[a])
        equal(t[at], i[a])
        val, _ = pa.forecast(field, a, b, labels[at])
        out[:, i[b]] = expit(val[[1, 4]])
    return out


def decide(base, locked, raw, food, regional, price):
    ref = base >= 0.5
    assert np.isfinite(raw).all()
    eligible = ~locked & ((np.array(raw) >= 0.5) == ref).all(0) & np.isfinite(price[0])
    assert np.isfinite(regional[:, eligible]).all() and np.isfinite(price[:, eligible]).all()

    def apply(*values):
        a = np.array([food, *values])
        switch = eligible & ((a >= 0.5) != ref).all(0)
        return np.where(switch, a.mean(0), base)

    return np.stack(
        [
            apply(regional[1], price[0]),
            apply(regional[0], price[1]),
            apply(regional[1]),
            apply(price[0]),
            apply(),
        ]
    )


def groups(base, main, cell, relaxed):
    other = (base >= 0.5) != (relaxed >= 0.5)
    mask = [base < 0.5, base >= 0.5, cell < 2, cell == 2, cell == 3, other, ~other]
    return np.where(mask, main, base)


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    digest = ar.tables(x, g)[1]
    fields = dict(pa.inputs(x, g))
    parts = []
    detail = []
    for key in ar.PANELS:
        fold, raw, stages, refs = extra.source(key, x, y, g, ids)
        inner = extra.refits(None, key, x, y, g, ids, fold, raw)
        base, alt = extra.decisions(fold, stages, inner, refs["ranked"])
        locked = (base >= 0.5) != (refs["ranked"] >= 0.5)
        reg = np.full((2, n), np.nan)
        price = np.full((2, n), np.nan)
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            spec = ar.specs(key, k, y, g, ids, cell, digest)
            equal(spec["q"], q[cell[q] < 4])
            equal(spec["t"], t[cell[t] < 4])
            with np.load(ar.OUT / f"{key}{k}.npz") as z:
                for field, value in spec.items():
                    equal(z[field], value)
                reg[:, spec["q"]] = z["scores"]
            price[:, q] = prices(fields, g, t, q, y[t], n)[:, q]
        main = decide(base, locked, [raw[0], raw[1], refs["ranked"]], stages[-1], reg, price)
        parts.append((base, main))
        detail.append((base, groups(base, main[0], cell[:n], alt["relaxed"]["main"])))
    result, ok = sleep_propensity.assess(y, g, parts, ARMS)
    rows, _ = sleep_propensity.assess(y, g, detail, GROUPS)
    scores = result["main"]
    net = np.subtract(scores["fixed"], scores["harmed"])
    advance = bool(ok and np.all(net > 0) and min(scores["by_split_log_gain"]) > 0)
    print(net, scores["by_split_log_gain"], advance)
    report = dict(
        protocol="f7c35d79",
        panels=ar.PANELS,
        order=["mean", "lower", "upper"],
        main=result,
        subsets=rows,
        advance=advance,
        limits="Models use shared bills and earlier selected offsets, and reuse outcomes across splits. Replaying the previous decision gate does not reproduce the historical classifier.",
    )
    (REPORT / "aligned_agreement.json").write_text(json.dumps(report, indent=2) + "\n")


def check_test():
    import pandas as pd
    from experiments.local_d14.roster_contrasts import ART, CACHE
    from experiments.local_d14 import late_stable

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    names, b = late_stable.scored()
    equal(names, ids[n:])
    cell = profiles(x, g)[0][n:]
    with np.load(ar.OUT / "test.npz") as z:
        for key, value in dict(
            ids=ids, labels=y, digest=ar.tables(x, g)[1], checkpoint=booking3.WEIGHT, seed=441
        ).items():
            equal(z[key], value)
        reg = z["scores"]
        peak = int(z["peak"])
    f, raw, stages, refs = extra.source("test", x, y, g, ids)
    inner = extra.refits(None, "test", x, y, g, ids, f, raw)
    best, alt = extra.decisions(f, stages, inner, refs["official"])
    equal(best >= 0.5, b >= 0.5)
    locked = (refs["official"] >= 0.5) != (b >= 0.5)
    assert locked.sum() == 24
    with np.load(CACHE / "aligned.npz") as z:
        equal(z["ids"], ids)
        paid = z["paid"][n:]
    blend = (raw[0] + raw[1]) / 2
    np.testing.assert_allclose(paid, np.where(cell < 2, (blend + raw[2]) / 2, blend), atol=1e-12, rtol=0)
    fields = dict(pa.inputs(x, g))
    price = prices(fields, g, np.arange(n), np.arange(n, len(ids)), y, len(g))[:, n:]
    scores = decide(b, locked, [raw[0], raw[1], paid], stages[-1], reg, price)
    picks = (scores >= 0.5) != (b >= 0.5)
    primary = picks[0]
    equal(scores[0, locked], b[locked])
    matches = (inner[:, 2, primary] >= 0.5) == (scores[0, primary] >= 0.5)
    subsets = groups(b, scores[0], cell, alt["relaxed"]["main"])
    sizes = ((subsets >= 0.5) != (b >= 0.5)).sum(1)
    overlap = {}
    for path in sorted((REPORT.parent / "online_iteration_d14" / "attempts").glob("*.json")):
        tab = pd.read_csv(ART / path.stem / "submission.csv")
        equal(tab.PassengerId, names)
        other = tab.Transported.to_numpy()
        conflict = other != (b >= 0.5)
        overlap[path.stem] = int((primary & conflict).sum())
    counts = {}
    for j, name in enumerate(ARMS):
        counts[name] = int(picks[j].sum())
    flags = [raw[0], raw[1], paid, reg[1], price[0], stages[-1]]
    active = (np.vstack(flags) >= 0.5) == (b >= 0.5)
    equal(primary, ~locked & np.isfinite(price[0]) & active[:3].all(0) & (~active[3:]).all(0))
    info = dict(
        protocol="f7c35d79",
        changes=counts,
        subsets=dict(zip(GROUPS, sizes.tolist(), strict=True)),
        peak_mib=peak,
        ids=names[primary].tolist(),
        up=(scores[0, primary] >= 0.5).tolist(),
        other_trials=overlap,
        refits=matches.sum(0).tolist(),
        same_without_alignment=int((picks[1] & primary).sum()),
        support_mean=scores[0, primary].round(4).tolist(),
    )
    print(info)
    (REPORT / "aligned_agreement_test.json").write_text(json.dumps(info, indent=2) + "\n")
    return names, b, scores[0]


def fit_test():
    import resource
    import sys
    import torch

    assert json.loads((REPORT / "aligned_agreement.json").read_text())["advance"]
    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert ar.sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    assert not np.intersect1d(g[: len(y)], g[len(y) :]).size
    cell = profiles(x, g)[0]
    variants, digest, _ = ar.tables(x, g)
    scores = np.full((2, len(ids) - len(y)), np.nan)
    for j in range(4):
        t = np.flatnonzero(cell[: len(y)] == j)
        q = np.flatnonzero(cell[len(y) :] == j)
        for k, tab in enumerate(variants):
            scores[k, q] = booking3.forecast(tab.iloc[t], y[t], tab.iloc[len(y) + q], 441)[:, 1]
        print(j, len(t), len(q), flush=True)
    equal(np.isfinite(scores).all(0), cell[len(y) :] < 4)
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    np.savez_compressed(
        ar.OUT / "test.npz",
        ids=ids,
        labels=y,
        digest=digest,
        peak=peak,
        checkpoint=booking3.WEIGHT,
        seed=441,
        scores=scores,
    )
    print(peak, "MiB")


def export():
    import pandas as pd
    from scipy.stats import rankdata
    from experiments.local_d14.roster_contrasts import ART, CACHE, ROOT
    from online_iteration_d11 import freeze

    names, parent, chosen = check_test()
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    flipped = np.flatnonzero((chosen >= 0.5) != (parent >= 0.5))
    expected = json.loads((REPORT / "aligned_agreement.json").read_text())
    assert len(flipped) == 7 and expected["advance"]
    fields = dict(pa.inputs(x, g))
    support = []
    all_masks = []
    panels = (*ar.PANELS, *(key for key in pa.late_transfer.PANELS if key not in ar.PANELS))
    for key in panels:
        fold, food, refs = pa.late_transfer.inputs(key, ids, g, n)
        regional = np.full(n, np.nan)
        aligned = np.full(n, np.nan)
        accepted = np.zeros(n, bool)
        check = key in ar.PANELS
        if check:
            with np.load(extra.ROOT / (key + ".npz")) as z:
                equal(z["ids"], ids[:n])
                equal(z["fold"], fold)
                pre, post = z["pred"][:, 1], z["pred"][:, 2]
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            assert not np.intersect1d(g[t], g[q]).size
            test = n + flipped
            vote = prices(fields, g, t, np.r_[q, test], y[t], len(g))[0]
            assert np.isfinite(vote[test]).all()
            support.append((vote[test] >= 0.5) == (chosen[flipped] >= 0.5))
            if not check:
                continue
            aligned[q] = vote[q]
            with np.load(ar.OUT / f"{key}{k}.npz") as z:
                regional[z["q"]] = z["scores"][1]
            u = np.vstack([refs["before"][q], pre[:, q]])
            v = np.vstack([food[q], post[:, q]])
            majority = refs["ranked"][q] >= 0.5
            confident = rankdata(abs(v - 0.5), axis=1) > rankdata(abs(u - 0.5), axis=1)
            switch = (u >= 0.5) == majority
            switch &= (v >= 0.5) != majority
            switch &= confident
            accepted[q] = switch[0] & (switch[1:].sum(0) >= 4)
        if not check:
            continue
        # Recompute the complete paid stage and test each decision against the frozen result.
        _, raw, _, _ = extra.source(key, x, y, g, ids)
        blend = 0.5 * (raw[0] + raw[1])
        paid = np.where(profiles(x, g)[0][:n] < 2, (blend + raw[2]) / 2, blend)
        np.testing.assert_allclose(paid, refs["ranked"], atol=1e-12, rtol=0)
        below = (paid < 0.5) & (raw[0] < 0.5) & (raw[1] < 0.5)
        above = (paid >= 0.5) & (raw[0] >= 0.5) & (raw[1] >= 0.5)
        rise = below & (aligned >= 0.5) & (regional >= 0.5) & ~accepted
        fall = above & (aligned < 0.5) & (regional < 0.5) & ~accepted
        main = (rise & (food >= 0.5)) | (fall & (food < 0.5))
        use = ar.PANELS.index(key)
        for idx, mask in (("main", main), ("up", main & rise), ("down", main & fall)):
            stat = expected["main"]["main"] if idx == "main" else expected["subsets"][idx]
            equal(
                [int((mask & (y != (paid >= 0.5))).sum()), int((mask & (y == (paid >= 0.5))).sum())],
                [stat[k][use] for k in ("fixed", "harmed")],
            )
        all_masks.append([rise, fall, main & rise, main & fall])
    rise, fall, up, down = np.stack(all_masks, axis=1)
    compare = {}
    for key, a, b in [("both", rise, fall), ("selected", up, down), ("rejected", rise & ~up, fall & ~down)]:
        cases = a | b
        compare[key] = dict(
            unique=int(cases.any(0).sum()),
            counts=np.bincount(cases.sum(0), minlength=4)[1:].tolist(),
            fixed=((a & (y == 1)) | (b & (y == 0))).sum(1).tolist(),
            harmed=((a & (y == 0)) | (b & (y == 1))).sum(1).tolist(),
            up=a.sum(1).tolist(),
            down=b.sum(1).tolist(),
        )
    assert len(support) == 20
    stability = np.sum(support, 0).tolist()
    print(compare, stability, flush=True)
    packet = dict(ids=names, parent=parent, old=parent, new=chosen, recipe="increment", weight=1.0)
    items = [
        ar.OUT / "test.npz",
        CACHE / "aligned.npz",
        CACHE / "late_stable.npz",
        REPORT / "aligned_agreement.json",
        REPORT / "aligned_agreement_test.json",
    ]
    evidence = dict(
        reference="59849904",
        protocol="9f26f749",
        exploratory=True,
        method="Preserve the incumbent unless all three base probabilities agree with it and both aligned payment models and food_density vote for the opposite class. Retain all 24 earlier changes.",
        caution="The mixed base probability reuses both other probabilities. The original ensemble has no exact out-of-fold replication. Previously explored outcomes are reused.",
        panels=ar.PANELS,
        base_comparison=compare,
        anchor_support_over_20=stability,
        sources={str(path.relative_to(ROOT)): ar.sha256(path) for path in items},
    )
    name = freeze("aligned_agreement", packet, evidence, batch="d14")
    file = ART / name / "submission.csv"
    frame = pd.read_csv(file)
    equal(frame.PassengerId, names)
    equal(frame.Transported, chosen >= 0.5)
    digest = ar.sha256(file)
    assert all(
        json.loads(path.read_text()).get("file_sha256") != digest
        for path in REPORT.parent.glob("*/online_attempts/*.json")
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-test", action="store_true")
    parser.add_argument("--check-test", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.export:
            export()
        elif args.check_test:
            check_test()
        elif args.fit_test:
            fit_test()
        else:
            run()
