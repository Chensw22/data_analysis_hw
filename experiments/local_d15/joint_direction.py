"""Apply only the new crossings to restored historical decisions and the current best file."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import (
    joint_corrections as jc,
    keep_vote as kv,
    receipt_complete as rc,
    receipt_ballot as ballot,
    relative_party as rp,
)

cv, rb = jc.cv, jc.rb
PROTOCOL = "abc60474"


def paired(f, y, prior, flag, allowed):
    flip = allowed & (prior != flag)
    gain = flip * np.where(y == flag, 1, -1)
    net = np.bincount(f, weights=gain, minlength=5).astype(int)
    cv.equal(net.sum(), gain.sum())
    return gain, dict(
        changed=int(flip.sum()),
        fixed=int((gain > 0).sum()),
        harmed=int((gain < 0).sum()),
        net=int(gain.sum()),
        by_fold=net.tolist(),
    )


def interval(unit, gain):
    # Collapse equally scoring orders before bootstrap to minimize memory use.
    _, labels = np.unique(unit, return_inverse=True)
    sums = np.bincount(labels, weights=gain)
    support, freq = np.unique(sums, return_counts=True)
    sims = np.random.default_rng(20270319).multinomial(len(sums), freq / len(sums), 9999) @ support
    cv.equal(int(freq @ support), int(gain.sum()))
    return [int(gain.sum()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def run():
    source = rp.inc.inputs()
    args, _, live, _, _, hashes = source
    x, y, g, ids = args
    n = len(y)
    pay, _, original = jc.ps.lin.design(x, g, ids)
    options, deck = jc.cr.study(x, g, pay, original)
    assert deck == rb.report("conditional_rank")["deck"]
    data, extra, _ = jc.cd.extended(args)
    ref, preds, plans, _ = jc.predictions(args, data, extra, options, pay)
    result = rb.report("joint_corrections")
    assert jc.official(ids[n:], ref[n:], preds[:, n:]) == result["formal"]
    cross = (preds >= 0.5) != (ref >= 0.5)
    cv.equal(cross[0], cross[1] | cross[2])
    cv.equal([cross[0, :n].sum(), cross[0, n:].sum()], [15, 10])
    _, _, f, _ = rb.load(args)
    for k, (_, q) in enumerate(plans):
        cv.equal(f[q], k)
    check = jc.predictions(args, data, extra, [options[0], options[1], options[-1]], pay)[1][0]
    stable = (check >= 0.5) == (preds[0] >= 0.5)
    bundle = rp.inputs(source)
    plain, restored, blocked, reserved, records = rc.complete(source, bundle, ballot)
    assert records == rb.report("receipt_complete")["expanded"]
    name, real, _, _, locked, _, _ = live
    official, p = rb.fr.four_choice.scored()
    cv.equal(name, official)
    cv.equal(real, p >= 0.5)
    cv.equal(locked.sum(), 34)
    assert not (locked & ~reserved).any()
    cv.equal(reserved.sum(), rb.report("fare_ballot")["protected"][1])
    target = preds[0] >= 0.5
    estimated = {}
    keep = True
    for key, mask in zip(jc.METHODS, cross, strict=True):
        use = mask[:n] & ~blocked
        gains = []
        stats = {}
        for tag, proxy in (("plain", plain), ("restored", restored)):
            gain, stats[tag] = paired(f, y, proxy[:n], target[:n], use)
            gains.append(gain)
            if key == "combined":
                keep &= int(gain.sum()) > 0 and min(stats[tag]["by_fold"]) >= 0
        worst = np.minimum(*gains)
        stats["order"] = interval(g[:n], worst)
        stats["block"] = interval((g[:n] - 1) // 128, worst)
        stats["blocked"] = int((mask[:n] & blocked).sum())
        if key == "combined":
            keep &= min(stats["order"][1], stats["block"][1]) > 0
        estimated[key] = stats
    flip = cross[0, n:] & ~locked
    new = np.where(flip, target[n:], real)
    cv.equal((new != real).sum(), 6)
    cv.equal(new[locked], real[locked])
    packet = rb.report("location_veto")["packet"]
    src = rb.ev.ROOT / packet["file"]
    assert rb.me.sha(src) == packet["sha256"]
    csv = pd.read_csv(src)
    cv.equal(csv.PassengerId, name)
    alternative = csv.Transported.to_numpy(bool)
    cv.equal((alternative != real).sum(), 74)
    test = dict(
        official_protected=int(locked.sum()),
        simulation_protected=int(reserved.sum()),
        extra_guard_overlap=int((reserved & (new != real)).sum()),
        up=int((new & ~real).sum()),
        down=int((~new & real).sum()),
        orders=len(np.unique(g[n:][new != real])),
        different_from_74=int((alternative != new).sum()),
        overlap=int(((alternative != real) & (new != real)).sum()),
        matched_9_point_among_ten=int((stable[n:] & flip).sum()),
        all_differences_9_point=int((~stable[n:]).sum()),
        historical_differences_9_point=int((~stable[:n]).sum()),
        simulation_mismatches=[int(((proxy[n:] != real) & flip).sum()) for proxy in (plain, restored)],
    )
    keep &= bool(stable[n:].all()) and test["extra_guard_overlap"] == 0
    candidate = kv.archive(name, new, keep, output=rc.OUT.parent / PROTOCOL / "transfer.csv")
    report = dict(
        protocol=PROTOCOL,
        source=hashes,
        methods=estimated,
        formal=test,
        packet=candidate,
        limits="Historical ballots are approximations. The ten test direction changes were known before evaluation. The protected production file has no test outcomes.",
    )
    print(estimated, test, candidate, flush=True)
    (cv.REPORT / "joint_direction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
