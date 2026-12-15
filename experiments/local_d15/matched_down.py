"""Stress the agreement rule under errors in the historical surrogate and missing coverage."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import keep_vote as kv
from experiments.local_d15.older_down import held_rank, rv, fr, late_transfer, MAIN, equal

PROTOCOL = "98dbf4f4"
SEED = 20270219
DRAWS = 10000
TRAIN = ("fixed", "harmed", "not_selected", "could_harm", "gap_harmed", "gap_extreme")
TEST = ("both", "sim_only", "actual_only", "neither")


def totals(orders, age, columns, rng):
    # Resample whole bookings including those contributing zero to the comparison.
    _, inv = np.unique(orders, return_inverse=True)
    band = (age >= 25).astype(int) + (age >= 45).astype(int)
    a = np.zeros((inv.max() + 1, 3, len(columns)), int)
    np.add.at(a, (inv, band), np.column_stack(columns).astype(int))
    values, count = np.unique(a.reshape(len(a), -1), axis=0, return_counts=True)
    samples = rng.multinomial(len(a), count / len(a), DRAWS) @ values
    out = np.concatenate((a.sum(0, keepdims=True), samples.reshape(DRAWS, 3, -1)))
    equal(out[0].sum(0), [c.sum() for c in columns])
    return out


def deduction(n, miss, total, cap):
    return np.minimum(cap, np.where(total == 0, cap, (n * miss + total - 1) // np.maximum(1, total)))


def stress(train, test):
    fixed, harmed, other, can_harm, omitted, extreme = np.moveaxis(train, 2, 0)
    common, sim, actual, neither = np.moveaxis(test, 2, 0)
    lost = deduction(fixed + harmed, sim, common + sim, fixed)
    extra = deduction(other, actual, actual + neither, can_harm)
    start = fixed - harmed

    def result(a):
        z = a.sum(1)
        return [int(z[0]), *np.quantile(z[1:], [0.025, 0.975]).round(3).tolist()]

    return dict(
        proxy=result(start),
        lost=result(lost),
        uncovered=result(omitted),
        matched=result(start - lost - omitted),
        without_proxy=result(start - lost - omitted - extra),
        extreme=result(start - lost - extreme),
    )


def run(protocol=PROTOCOL, recover=None, *, report_name="historical_gap.json"):
    x, y, g, ids = fr.cv.b.load_manifest()
    n = len(y)
    cell = fr.cv.at.profiles(x, g)[0]
    age = x.Age.to_numpy(float)
    data = rv.designs(ids)
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    _, test, _, actual = rv.full(data, x, y, g, ids, cell)
    names, p = fr.four_choice.scored()
    equal(names, ids[n:])
    real = p >= 0.5
    protected = real != (late_transfer.official(names) >= 0.5)
    equal(protected.sum(), 34)
    use = cell[n:] == 4
    equal(actual, real[use])
    with np.load(fr.CACHE) as z:
        equal(z["ids"], names)
        target = use & (z["ranked"] >= 0.5) & (z["combined"] < 0.5) & ~protected
        equal(test[0, 2], z["combined"][use] >= 0.5)
    proxy = np.zeros(len(real), bool)
    proxy[use] = test[MAIN, 0]
    move = target & proxy & real
    test_flags = [move, target & proxy & ~real, target & ~proxy & real, target & ~proxy & ~real]
    equal(np.sum(test_flags, axis=0), target)
    equal([a.sum() for a in test_flags[:3]], [75, 7, 8])
    candidate = real & ~move
    equal(candidate[protected], real[protected])
    equal(real.astype(int) - candidate, move)
    print("Test", move.sum(), len(np.unique(g[n:][move])), flush=True)

    idx, held, _, f = rv.hold(data, x, y, g, ids, cell)
    assert len(idx) == len(np.unique(idx)) == 1637 and (cell[idx] == 4).all()
    base = held_rank(ids, y, cell, idx, f)

    def mask(v):
        a = np.zeros(n, bool)
        a[idx] = v
        return a

    selected = mask(base & ~held[MAIN, 2] & held[MAIN, 0])
    other = mask(base & ~held[MAIN, 2] & ~held[MAIN, 0])
    missing = (cell[:n] == 4) & ~mask(np.ones(len(idx), bool))
    equal(missing.sum(), 140)
    fold, combined, _, hashes = fr.sc.inputs(y, g, ids)
    paths = [
        fr.cv.b.output_dir(False, False, seed=fr.cv.SEED) / "replay.npz",
        fr.cv.OUT / "replay.npz",
        fr.tw.OUT / "replay.npz",
    ]
    rank = np.zeros_like(combined, dtype=bool)
    for j, (file, count) in enumerate(zip(paths, (3, 6, 12), strict=True)):
        with np.load(file) as z:
            equal(z["ids"], ids[:n])
            equal(z["fold"], fold % count)
            rank[j] = z["ranked"] >= 0.5
    shifts = rank & (combined < 0.5) & missing
    truth = y == 1
    gap = truth & shifts.any(0)
    details = None
    if recover is not None:
        down, details = recover(x, y, g, ids, missing)
        assert not down[~missing].any()
        gap = truth & down
    columns = [selected & ~truth, selected & truth, other, other & truth, gap, missing & truth]
    equal([c.sum() for c in columns[:3]], [105, 53, 53])
    by_fold = np.bincount(f, weights=(selected * (1 - 2 * y))[idx]).astype(int)
    equal(by_fold, [14, 12, 10, 12, 4])
    rng = np.random.default_rng(SEED)
    a = totals(g[:n], age[:n], columns, rng)
    b = totals(g[n:], age[n:], test_flags, rng)
    pooled = stress(a.sum(1, keepdims=True), b.sum(1, keepdims=True))
    stratified = stress(a, b)
    print("Train", a[0], "Test", b[0], pooled, stratified, flush=True)
    keep = min(pooled["matched"][1], stratified["matched"][1]) > 0 and by_fold.min() >= 0
    packet = kv.archive(names, candidate, keep, output=kv.ma.mf.OUT.parent / protocol / "matched_down.csv")
    print(packet, flush=True)
    report = dict(
        protocol=protocol,
        sources=hashes,
        seed=SEED,
        draws=DRAWS,
        age_bands=["under_25_or_missing", "25_to_44", "45_plus"],
        train_columns=TRAIN,
        test_columns=TEST,
        train=a[0].tolist(),
        test=b[0].tolist(),
        changes_by_order=int(len(np.unique(g[n:][move]))),
        historical_by_fold=by_fold.tolist(),
        missed_down=shifts.sum(1).tolist(),
        missed_down_positive=shifts[:, truth].sum(1).tolist(),
        summary_order=["point", "lower", "upper"],
        pooled=pooled,
        stratified=stratified,
        packet=packet,
        limits="Exploratory after earlier comparisons. Assumes the observed proxy disagreement rates transfer and three other fits cover possible harmful changes on missing rows. Extreme charges all uncovered positives. The resampling is conditional on fitted predictions. No leaderboard labels or uploads.",
    )
    filename = "matched_down.json"
    if details is not None:
        prev = json.loads((fr.cv.REPORT / filename).read_text())
        equal(prev["packet"]["sha256"], packet["sha256"])
        equal(prev["test"], report["test"])
        filename = report_name
        report["replay"] = details
        report["limits"] = (
            "The matched set is unchanged. The recovered eligibility gate replaces the union of three alternative fits in the deduction. The old vote remains unknown for these 140 people. Proxy rates are assumed to transfer. No leaderboard labels or uploads."
        )
    (fr.cv.REPORT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
