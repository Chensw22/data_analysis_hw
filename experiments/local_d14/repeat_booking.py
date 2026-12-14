"""Re-estimate the 911dd10 local and candidate sequences on a second three-fold partition."""

import argparse
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    block_priority,
    booking3,
    booking3_eval,
    block_validation,
    companion_sleep,
    fare_peers,
    f_density,
    nearby_services,
    mars_tariff,
    selective_full,
    service_transfer,
)
from experiments.local_d14.roster_contrasts import CACHE, REPORT, budgets, odds, profiles, sha256

DIR = booking3.output_dir(False, True)
BASES = ("global_pair", "blend", "payer_age")
NAMES = ("companion_sleep", "fare_peers", "f_density", "nearby_services")


def extra(x, y, g, ids, cell, inner):
    peer = companion_sleep.feature(*companion_sleep.design(x, ids, g)[1:])
    age = x.Age.to_numpy(float)
    total, count, _, _ = budgets(x, g, cell)
    eligible = (cell < 2) & np.isfinite(total) & np.isfinite(age)
    fares = fare_peers.contrast(fare_peers.neighbors(eligible, age, g, total + 0.5 * count))
    fixed = np.array([peer, fares])
    data = nearby_services.inputs(x, g)
    deck, side, pos = data[:3]
    target = (cell == 0) & (np.bincount(g)[g] == 1)
    solo = f_density.density(pos, side, target, deck == "F")[: f_density.LIMIT]
    services = nearby_services.design(data)
    output = np.full((len(NAMES), len(y)), np.nan)
    selected = []
    for t, q, p in inner:
        assert np.isnan(output[:, q]).all() and not np.intersect1d(g[t], g[q]).size
        d, w = y[t] - p, p * (1 - p)
        a = fixed[:, t]
        b = (a @ d) / (companion_sleep.PENALTY + a**2 @ w)
        single, r = f_density.choose(solo[None], t, q, d, w, f_density.PENALTY)
        group, s = nearby_services.choose(services, t, q, d, w, nearby_services.PENALTY)
        output[:, q] = np.vstack([fixed[:, q] * b[:, None], single, group.sum(0)])
        selected.append(dict(single=int(r[0]), party=s.tolist()))
    covered = inner[0][1] if len(inner) == 1 else slice(None)
    assert np.isfinite(output[:, covered]).all()
    return dict(zip(NAMES, output, strict=True)), selected


def models(x, y, g, ids, repeat, *, macro=False):
    n = len(y)
    cell = profiles(x, g)[0]
    blocked = not (repeat or macro)
    opts = dict(blocked=blocked, repeat=repeat, macro=macro)
    directory = booking3.output_dir(**opts)
    fold = booking3.partition(g, n, **opts)
    splits = [booking3.split(g, n, k, **opts) for k in np.unique(fold)]
    pair, region, expert, peak = booking3_eval.predictions(x, y, g, ids, cell, **opts)
    inner = []
    if not blocked:
        raw, _ = booking3_eval.stages(x, y, g, ids, fold, pair, region, expert, inner=inner)
    else:
        with np.load(directory / "comparison.npz") as z:
            for k, v in dict(
                ids=ids[:n], group=g[:n], y=y, fold=fold, global_pair=pair, region=region
            ).items():
                np.testing.assert_array_equal(z[k], v)
            inner = [(t, q, z[f"inner{i}"]) for i, (t, q) in enumerate(splits)]
            raw = {k: z[k] for k in BASES}
    inputs, party_peak = block_priority.refit(x, y, g, ids, directory, splits)
    deltas, _ = block_validation.shifts(x, y, g, ids, cell, inner)
    more, radii = extra(x, y, g, ids, cell, inner)
    stages = block_validation.replay(raw["payer_age"], {**deltas, **more})
    local = {**raw, **stages}
    candidates = {}
    for k in BASES:
        p = raw[k]
        shift = block_priority.proposals(p, region, expert, inputs, deltas)["compact"]
        compact = expit(odds(p) + shift)
        wide = expit(odds(compact) + selective_full.change(compact, local["fare_peers"], cell[:n]))
        services = expit(odds(wide) + service_transfer.apply(p, wide, cell[:n], more["nearby_services"]))
        candidates[k] = dict(base=p, compact=compact, wide=wide, services=services)
    return fold, local, candidates, inner, radii, max(peak, party_peak)


def compare(y, g, fold, candidates):
    result = {}
    for k, v in candidates.items():
        result[k] = {}
        for key in ("base", "compact", "wide"):
            result[k][key] = booking3_eval.summary(y, g, fold, v[key], v["services"])
    return result


def replay():
    x, y, g, ids = booking3.load_manifest()
    fold, local, candidates, *_ = models(x, y, g, ids, False)
    err = {}
    for k in NAMES:
        with np.load(CACHE / f"{k}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            prev = z["block"][: len(y)]
        np.testing.assert_allclose(local[k], prev, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(local[k] >= 0.5, prev >= 0.5)
        err[k] = float(np.max(abs(local[k] - prev)))
    prior = json.loads(service_transfer.DETAILS.read_text())["validation"]
    results = compare(y, g, fold, candidates)
    for k, v in results.items():
        for name, r in v.items():
            old = prior["block_" + k][name]
            for field in ("net", "fixed", "harmed", "by_fold", "log_gain"):
                assert old[field] == r[field], (k, name, field)
    print("block replay", err, flush=True)
    return err


def run():
    err = replay()
    x, y, g, ids, _, hard, _ = nearby_services.load()
    n = len(y)
    with np.load(service_transfer.LOCAL) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        for k in ("chosen", "aligned", "third", "block"):
            hard &= (z[k][:n] >= 0.5) != y
    assert hard.sum() == 772
    fold, local, candidates, inner, radii, peak = models(x, y, g, ids, True)
    # Supplemental comparison specified after starting the refit, before scoring.
    tariff = mars_tariff.inputs(x, g)
    step = np.zeros(n)
    for t, q, p in inner:
        use, value, _ = mars_tariff.estimate(tariff, g, t, q, y[t] - p, p * (1 - p))
        step[q[use]] = value[0]
    local["mars_tariff"] = expit(odds(local["nearby_services"]) + step)
    result = compare(y, g, fold, candidates)
    final = local["nearby_services"]
    still = hard & ((final >= 0.5) != y)
    report = dict(
        protocol="0cbb0f1",
        frozen_model="911dd10",
        seed=booking3.REPEAT_SEED,
        method="Permute sorted unique orders and take remainder modulo three. Refit all supervised components within each training partition. Compare wide_services to three reference models and both earlier plans on matched folds. Primary reference is payer_age. Main index is the unlabeled roster.",
        limits="The partition is new but outcomes have been used for model selection. Reference models stand in for the public incumbent. Order bootstrap conditions on the fitted predictions. Previous common errors are diagnostic only.",
        rows=n,
        orders=int(len(np.unique(g[:n]))),
        sizes=np.bincount(fold).tolist(),
        peak_mib=peak,
        parent_sha256=sha256(service_transfer.LOCAL),
        block_replay_max_error=err,
        selected_radii=radii,
        prior_errors=int(hard.sum()),
        still_wrong=int(still.sum()),
        common_by_cell=np.bincount(profiles(x, g)[0][:n][still], minlength=6).tolist(),
        gap_to_98=(n * 98 + 99) // 100 - int(((final >= 0.5) == y).sum()),
        stages={},
        candidates=result,
        supplemental_mars=booking3_eval.summary(y, g, fold, final, local["mars_tariff"]),
    )
    prev = local["global_pair"]
    for k in (*BASES, "mars_neighborhood", *NAMES):
        r = booking3_eval.summary(y, g, fold, prev, local[k])
        report["stages"][k] = r
        print(k, r["correct"], r["net"], r["by_fold"], r["log_gain"])
        prev = local[k]
    for k, v in result.items():
        for name, r in v.items():
            print(k, name, r["correct"], r["net"], r["by_fold"], r["log_gain"])
    np.savez_compressed(
        DIR / "comparison.npz",
        ids=ids[:n],
        y=y,
        group=g[:n],
        fold=fold,
        **local,
        **{f"inner{i}": p for i, (_, _, p) in enumerate(inner)},
        **{k + "_" + name: p for k, v in candidates.items() for name, p in v.items() if name != "base"},
    )
    (REPORT / "repeat_booking.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--party", action="store_true")
    mode.add_argument("--party128", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(3 if args.party or args.party128 else 1):
        if args.replay:
            replay()
        elif args.party or args.party128:
            _, y, g, _ = booking3.load_manifest()
            opts = dict(blocked=False, repeat=args.party, macro=args.party128)
            block_priority.party(
                booking3.output_dir(**opts), [booking3.split(g, len(y), k, **opts) for k in range(3)]
            )
        else:
            run()
