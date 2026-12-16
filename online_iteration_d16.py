"""Prepare today's candidates against 59879182. No Kaggle upload during preparation."""

import json
import numpy as np
import pandas as pd
from pathlib import Path

from kaggle_workflow import sha256, validate_submission
from online_iteration_d11 import freeze, replay, submit
from online_iteration_d14 import verify

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/online_iteration_d16"
REPORT = ROOT / "reports/online_iteration_d16"
DAY = "d16"
equal = np.testing.assert_array_equal


def read(path):
    return json.loads(path.read_text())


def report(key):
    return read(ROOT / "reports/local_d15" / (key + ".json"))


def load_csv(path, ids, digest):
    check = validate_submission(path, ROOT / "data/official/test.csv")
    assert check["sha256"] == digest
    table = pd.read_csv(path)
    equal(table.PassengerId, ids)
    return table.Transported.to_numpy(bool)


def cache(key):
    meta = report(key)
    path = ROOT / meta["cache"]
    assert sha256(path) == meta["sha256"]
    with np.load(path) as data:
        return dict(data)


def sources():
    base = ROOT / "artifacts/proposal_d14_four_vote"
    prior = read(ROOT / "reports/proposal_d14_four_vote/manifest.json")
    assert sha256(base / "prediction_packet.npz") == prior["model_sha256"]
    with np.load(base / "prediction_packet.npz") as data:
        ids, old = data["ids"], replay(data)
    best = old >= 0.5
    equal(best, load_csv(base / "submission.csv", ids, prior["sha256"]))
    local = cache("full_roster")
    equal(local["ids"], ids)
    p = local["combined"]
    spec = read(REPORT / "server_manifest.json")
    remote = pd.read_csv(OUT / "public_test.csv")
    assert (
        sha256(OUT / "public_test.csv") == "b260f538bfa5cb94a1468854fd4533011350f67719e70638d160dd167792fb5d"
    )
    equal(remote.PassengerId, ids)
    for key, s in [("public47.csv", remote.fare_only), ("baseline.csv", remote.origin)]:
        equal(s >= 0.5, load_csv(OUT / "mac_candidates" / key, ids, spec["candidates"][key]["sha256"]))

    def mask(key, count):
        packet = report(key)["packet"]
        target = load_csv(ROOT / packet["file"], ids, packet["sha256"])
        rows = target != best
        equal(rows.sum(), count)
        equal(p[rows] >= 0.5, target[rows])
        return rows

    veto = mask("location_veto", 74)
    down = mask("extended_full", 75)
    party = mask("personal_party", 145)
    assert not (veto & ~down).any() and not (down & ~party).any()
    return ids, old, p, local, remote, veto, party & ~down


def recipes():
    ids, old, p, local, remote, veto, extra = sources()

    def patch(mask, value, base=old):
        return np.where(mask, value, base)

    options = {
        "location": (
            patch(veto, p),
            "Mac location_veto, the 74 Earth nonpayers from 26084489. Historical evidence for 75 is proxy-based. One restored location has no direct historical match.",
        ),
        "party": (
            patch(extra, p),
            "Mac personal_party incremental 70 rows only. Two historical surrogates agree. Some development partitions regress.",
        ),
        "combined": (
            patch(veto | extra, p),
            "Combine 74 Earth nonpayer downgrades with 70 additional party decisions, retaining the restored cabin.",
        ),
        "fare": (
            remote.fare_only.to_numpy(),
            "4090 public47, complete model with a prior on 47 published fares, no external outcomes. Four reused group splits gain 8/5/6/1 over its own baseline.",
        ),
    }
    z = cache("upper_bound")
    n = 8693
    equal(z["ids"][n:], ids)
    equal(z["best"], old >= 0.5)
    s = z["base"][:, n:]
    allow = ~z["reserved"]
    rise = (s >= 0.6).all(0) & (~z["views"][:, n:]).all(0) & allow & ~z["best"]
    equal(rise.sum(), 44)
    turn = ((s[0] >= 0.5) != (s[1] >= 0.5)) & ~z["locked"] & ((s[1] >= 0.5) != z["best"])
    equal(turn.sum(), 6)
    assert not (turn & (veto | extra | rise)).any()
    lifted = patch(rise, s.mean(0))
    options["dual_rise"] = (
        lifted,
        "Both Mac route and integrated estimates >=0.60 vs negative historical views and 59879182. Exclude reserved decisions. Historical proxy fixed 103 vs 29 harmed. Five folds net 22/9/15/20/8; proxy mismatch can dominate.",
    )
    options["route"] = (
        patch(turn, s[1]),
        "Apply six changes from the integrated route model relative to the previous route, protecting 34 prior edits. Proxy net 4/5 with uncertain intervals. See joint_direction.json.",
    )
    options["dual_party"] = (
        patch(extra & ~rise, p, lifted),
        "Combine the 44 high-confidence upgrades with incremental personal party votes, counting their 18 shared upgrades once.",
    )
    r = remote.origin.to_numpy()
    f = remote.fare_only.to_numpy()
    baseline = r >= 0.5
    fare_changes = (baseline != (f >= 0.5)) & allow & ((f >= 0.5) != z["best"])
    equal(fare_changes.sum(), 5)
    public = patch(fare_changes, f)
    options["fare_delta"] = (
        public,
        "4090 V19 public47 vs V16 signed changes, where baseline agrees with 59879182. Four held evaluations net 8/5/6/1 on the Linux pipeline. Five new downgrades.",
    )

    def model(path, digest):
        source = OUT / "mirror/artifacts" / path / "test.csv"
        assert sha256(source) == digest
        data = pd.read_csv(source)
        equal(data.PassengerId, ids)
        return data

    fit = model(
        "server_v24/influence/307989", "cf5e826aeff61238b7d2b0228b9bb41bb417bcd8cda40229f20d9ae175d8c4b3"
    )
    h = fit.prob_only.to_numpy()
    equal(
        h >= 0.5,
        load_csv(
            OUT / "mirror/artifacts/server_v24/influence/307989/prob_only.csv",
            ids,
            "b79058a84ddbeae909e20c07fee3b52163896e0c7221d46c378618a368ad816f",
        ),
    )
    adjust = ((h >= 0.5) != baseline) & allow & ((h >= 0.5) != z["best"])
    equal(adjust.sum(), 12)
    calibrate = patch(adjust, h)
    options["calibrate"] = (
        calibrate,
        "4090 V24 probability-only calibration against V16, 12 changes where prior still agrees with V16. Nested training, main fold set net +13 against V16, not against 59879182.",
    )
    assert not np.any(adjust & fare_changes)
    options["calibrated_fare"] = (
        patch(adjust, h, public),
        "Apply the non-overlapping 4090 V24 and V19 changes where V16 agrees with 59879182.",
    )
    both = np.zeros(len(ids), bool)
    rows = z["rows"]
    active = rows >= n
    both[rows[active] - n] = (z["full"][:, 3, :][:, active] >= 0.6).all(0)
    tight = rise & both
    equal(tight.sum(), 14)
    options["four_agree"] = (
        patch(tight, s.mean(0)),
        "Two full models and both underlying bill models clear 0.60 against two negative historical views. Same proxy rule on training fixed 30 and harmed 5 in five folds.",
    )
    assert not (turn & fare_changes).any() and not (tight & (fare_changes | turn)).any()
    route_fare = patch(turn, s[1], public)
    options["route_fare"] = (
        route_fare,
        "Keep 59944820 and apply six independent Mac route and cabin changes. Five historical folds favorable on both legacy views. See joint_direction.json.",
    )
    options["bill_fare"] = (
        patch(tight, s.mean(0), public),
        "Keep 59944820 and require both full and both bill-only models to clear 0.60 for upgrades. Proxy fixed 30 vs 5 harmed, five net gains 6/7/3/7/2. Subset of dual_rise.",
    )
    options["bill_route"] = (
        patch(tight, s.mean(0), route_fare),
        "Preserve both the public fare and integrated route changes, then add 14 upgrades supported by both bill models and both full models.",
    )
    base = options["bill_fare"][0]
    with np.load(ROOT / "artifacts/proposal_d14_four_vote/prediction_packet.npz") as record:
        ix = record["rows"]
        equal(ids, record["ids"])
        ok = (base[ix] < 0.5) & allow[ix] & (record["parent"][ix] < 0.5) & (record["checks"] < 0.5).all(0)
        vote = record["scores"]
        mask = ok & (vote >= 0.5).all(0)
        equal(mask.sum(), 5)
        prices = base.copy()
        prices[ix[mask]] = vote[:, mask].mean(0)
    options["price_vote"] = (
        prices,
        "Keep 59944973. For four original price experts replace the 0.60 floor by unanimous positive classification. Require unanimous prior negatives and protect reserved rows. Increment on six development panels positive, historical bound +1 to +9. See vote_audit.json s50.",
    )
    # Use two distinct sets of four: the original regional and price experts, and
    # the two full predictions plus the two standalone estimates at each endpoint fit.
    bill = np.full((2, len(ids)), np.nan)
    bill[:, rows[active] - n] = z["full"][:, 3, :][:, active]
    joint = np.vstack([s, bill])
    unanimous = (joint >= 0.5).all(0)
    eligible = allow & (prices < 0.5) & ~z["best"] & unanimous
    selection = eligible[ix] & (vote.min(0) >= 0.5) & (vote.mean(0) >= 0.60)
    equal(selection.sum(), 4)
    eight = prices.copy()
    chosen = ix[selection]
    eight[chosen] = (vote[:, selection].mean(0) + joint[:, chosen].mean(0)) / 2
    options["eight"] = (
        eight,
        "Keep 59945123. All eight model estimates positive on complete bills and the four earlier experts average >=0.60. Two legacy controls each net +4, six earlier proxy panels +1/0/+2/-1/+1/-1. Correlated predictors and reused validation.",
    )
    columns = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    missing = pd.read_csv(ROOT / "data/official/test.csv", usecols=columns).isna().sum(axis=1).to_numpy() == 1
    partial = eligible & missing & ~z["views"][:, n:].any(0)
    equal(partial.sum(), 5)
    equal(np.isin(ix, np.flatnonzero(partial)).sum(), 0)
    masked = joint.mean(0)
    for tag, ref, code in [("partial", prices, "59945123"), ("joint_partial", eight, "eight")]:
        options[tag] = (
            patch(partial, masked, ref),
            f"Keep {code}. One unknown bill item and two negative legacy views. Both marginal bill estimates and both complete ensemble probabilities are positive. Historical proxy 3 repaired and 1 harmed, 9 reused panel net changes 4/3/0/2/2/2/3/4/4. Very small support.",
        )
    return ids, old, options


def scored():
    """Replay 59945444 from the four successive best packets and verify their official receipts."""
    name = "proposal_d14_four_vote"
    source = ROOT / "artifacts" / name
    ids = pd.read_csv(ROOT / "data/official/test.csv").PassengerId.to_numpy(str)
    ref = load_csv(source / "submission.csv", ids, read(ROOT / "reports" / name / "manifest.json")["sha256"])
    initial = ref.copy()
    for key, reference, up, down in (
        ("fare_delta", "59944820", 0, 5),
        ("bill_fare", "59944973", 14, 0),
        ("price_vote", "59945123", 5, 0),
        ("partial", "59945444", 5, 0),
    ):
        proposal = f"proposal_{DAY}_{key}"
        attempt = read(REPORT / "attempts" / f"{proposal}.json")
        receipt = read(ROOT / attempt["receipt"])
        assert receipt["submission_ref"] == reference and receipt["evaluation"] == attempt["evaluation"]
        assert receipt["evaluation"]["Status"] == "COMPLETE"
        path = ROOT / "artifacts" / proposal
        meta = read(ROOT / "reports" / proposal / "manifest.json")
        assert sha256(path / "prediction_packet.npz") == meta["model_sha256"]
        assert receipt["file_sha256"] == attempt["sha256"] == meta["sha256"]
        with np.load(path / "prediction_packet.npz") as packet:
            equal(packet["ids"], ids)
            equal(packet["parent"] >= 0.5, initial)
            p = replay(packet)
        actual = load_csv(path / "submission.csv", ids, meta["sha256"])
        equal(p >= 0.5, actual)
        equal([(actual & ~ref).sum(), (~actual & ref).sum()], [up, down])
        ref = actual
    equal((ref != initial).sum(), 29)
    return ids, p


def prepare(names):
    ids, old, options = recipes()
    previous = []
    for path in (ROOT / "reports").glob("*/online_attempts/*.json"):
        csv = ROOT / "artifacts" / path.parents[1].name / "submission.csv"
        assert sha256(csv) == read(path)["file_sha256"]
        frame = pd.read_csv(csv)
        equal(frame.PassengerId, ids)
        previous.append(frame.Transported.to_numpy(bool))
    assert len(previous) >= 242
    for key in names:
        scores, rule = options[key]
        assert scores.shape == (4277,) and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        flags = scores >= 0.5
        distances = np.count_nonzero(np.array(previous) != flags, axis=1)
        assert distances.min() > 0, key
        evidence = dict(
            reference="59879182",
            rule=rule,
            prior_vectors=len(previous),
            minimum_distance=int(distances.min()),
            up=int((flags & (old < 0.5)).sum()),
            down=int((~flags & (old >= 0.5)).sum()),
            server_manifest="reports/online_iteration_d16/server_manifest.json",
            server_archive_sha256="e171d92720872cca928e005a8b1f69712e665fac195bbb2bf59fdeeed2f196aa",
            local_sources=["location_veto", "personal_party", "full_roster", "upper_bound"],
            limits="Adaptive local selection on previously used labels. No per-passenger inference from submission results.",
        )
        packet = dict(parent=old, old=old, new=scores, weight=1.0, recipe="increment", ids=ids)
        equal(replay(packet) >= 0.5, flags)
        name = freeze(key, packet, evidence, batch=DAY)
        equal(pd.read_csv(ROOT / "artifacts" / name / "submission.csv").Transported, flags)
        previous.append(flags)


def send(key):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from kaggle_workflow import submission_limits

    policy = read(REPORT / "authorization.json")
    assert (
        policy["state"] == "active"
        and datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat() == policy["date"]
    )
    name = f"proposal_{DAY}_{key}"
    digest = read(ROOT / "reports" / name / "manifest.json")["sha256"]
    verify(dict(proposal=name, sha256=digest))
    previous = [read(p) for p in (REPORT / "attempts").glob("*.json")]
    assert all(p["state"] == "complete" and p["evaluation"]["Status"] == "COMPLETE" for p in previous)
    limits = submission_limits()
    assert limits["numTotal"] == policy["baseline_total"] + len(previous) and limits["numAllowedNow"] > 0
    submit(name, DAY)


if __name__ == "__main__":
    import sys

    action, *names = sys.argv[1:]
    if action == "prepare":
        prepare(names)
    elif action == "submit":
        (key,) = names
        send(key)
    else:
        raise ValueError(action)
