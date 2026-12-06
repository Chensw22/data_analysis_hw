"""Use label-free retrieval confidence to distinguish strong and forced partner links."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import PROPOSAL, features
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.partner_link_reliability_d06.calibrate import calibration
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

REPORT = ROOT / "reports/partner_link_reliability_d06"
ART = ROOT / "artifacts" / REPORT.name
SOURCE = ART.parent / "booking_party_matching_d06"
ARMS = ("strength", "sham_strength", "feature", "sham_feature")


def setups():
    full, left, right, groups, ids = manifest(ROOT)
    x, extra, y, g, order = features()
    np.testing.assert_array_equal(g, groups)
    np.testing.assert_array_equal(ids, order)
    h = sha256(REPORT / "protocol.json")
    file = ART / "confidence.npz"
    if not file.exists():
        with np.load(SOURCE / "pairs.npz") as z:
            saved = dict(zip(z["booking"], z["real"], strict=True))
        real, sham, stats = calibration(full, left, right, saved)
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            g=g,
            real=real[g],
            sham=sham[g],
            spec=h,
            pair=sha256(SOURCE / "pairs.npz"),
            stats=json.dumps(stats),
        )
        tmp.replace(file)
    with np.load(file) as z:
        np.testing.assert_array_equal(z["g"], g)
        assert z["spec"] == h and z["pair"] == sha256(SOURCE / "pairs.npz")
        conf, stats = np.stack([z["real"], z["sham"]]), json.loads(z["stats"].item())
    (REPORT / "calibration.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("calibration", stats, flush=True)
    ids0, y0, base, mask, later = load()
    _, _, alt, altmask, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, ids0)
    np.testing.assert_array_equal(y, y0)
    table = pd.concat([x, extra], axis=1)
    return (table, conf, y, g, ids, (base, alt)), (mask, altmask), later, stats


def original(tag, ids):
    t, q = get_rows(tag)
    if tag == "full":
        with np.load(ART.parent / PROPOSAL / "prediction_packet.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            return z["old"], z["new"]
    with (
        np.load(SOURCE / (tag + ".npz")) as z,
        np.load(ART.parent / "catboost_cabin_graph_d06" / (tag + ".npz")) as raw,
    ):
        for packet in (z, raw):
            np.testing.assert_array_equal(packet["q"], q)
            np.testing.assert_array_equal(packet["ids"], ids[q])
            np.testing.assert_array_equal(np.sort(packet["t"]), np.sort(t))
        return raw["p"][raw["arms"].tolist().index("raw")], z["real"]


def forecast(tag, data):
    table, conf, y, g, ids, parents = data
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    t = t[np.argsort(ids[t], kind="stable")]
    raw, hard = original(tag, ids)
    path = ART / (tag + ".npz")
    spec = sha256(ART / "confidence.npz")
    if not path.exists():
        native = []
        for v in conf:
            frame = table.assign(PartnerRecovery=v)
            pool = Pool(
                frame.iloc[t],
                y[t],
                group_id=g[t],
                cat_features=[c for c in frame if c in CATEGORIES],
                thread_count=1,
            )
            clf = CatBoostClassifier(**dict(SETTINGS, thread_count=1)).fit(pool)
            native.append(clf.predict_proba(frame.iloc[q], thread_count=1)[:, 1])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=q, t=t, labels=y[t], ids=ids[q], p=native, spec=spec)
        tmp.replace(path)
    with np.load(path) as z:
        for k, v in (
            ("q", q),
            ("t", t),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("spec", spec),
        ):
            np.testing.assert_array_equal(z[k], v)
        native = z["p"]
    reliability = np.nan_to_num(conf[:, q], nan=0.5)
    effects = np.concatenate(
        [(reliability - 0.5) * (logit(hard) - logit(raw)), logit(native) - logit(hard)]
    )
    base = parents[int(tag.startswith("alt"))][q]
    moved = replay(base, 0.5, expit(effects), 0.25, 1e-7)
    return q, base, moved, effects, sha256(path)


def main():
    data, masks, later, aux = setups()
    _, _, y, _, ids, _ = data
    r = dict(
        protocol=sha256(REPORT / "protocol.json"),
        confidence=sha256(ART / "confidence.npz"),
        reference="59446939",
    )
    test, test_base, test_move, test_effect, r["full"] = forecast("full", data)
    np.testing.assert_array_equal(
        ids[test],
        pd.read_csv(
            ROOT / "data/official/test.csv", usecols=["PassengerId"]
        ).PassengerId,
    )
    r["test_changes"] = ((test_move >= 0.5) != (test_base >= 0.5)).sum(1).tolist()
    for prefix, scope in zip(("fold", "alt"), masks, strict=True):
        batches = []
        folds = {}
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, base, moved, _, digest = forecast(tag, data)
            batch = [comparison(y[q], base, a)["net"] for a in moved]
            folds[tag] = dict(packet=digest, net=batch)
            print(tag, batch, flush=True)
            batches.append((q, base, moved))
        q, base, moved = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
        r[prefix] = {"folds": folds}
        for name, take in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                arm: comparison(y[q[take]], base[take], m[take])
                for arm, m in zip(ARMS, moved, strict=True)
            }
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    r["eligible"] = []
    for i in (0, 2):
        arm = ARMS[i]
        h, v = [r[k]["overall"][arm]["net"] for k in ("fold", "alt")]
        baseline = sum(r[k]["overall"][ARMS[i + 1]]["net"] for k in ("fold", "alt"))
        if (
            aux["brier"] < aux["prior_brier"]
            and min(h, v) >= 0
            and h + v > max(0, baseline)
            and r["fold"]["later"][arm]["net"] >= 0
            and r["test_changes"][i]
        ):
            r["eligible"].append(arm)
    for arm in r["eligible"]:
        i = ARMS.index(arm)
        freeze(
            ids[test],
            test_base,
            np.full(len(test), 0.5),
            expit(test_effect[i]),
            test_move[i],
            r,
            version="rank_first_partner_reliability_" + arm,
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
