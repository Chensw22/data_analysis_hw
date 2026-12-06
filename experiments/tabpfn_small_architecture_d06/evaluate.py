"""Score checkpoint changes against the fixed tied-probability mean and the conditional shuffle."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission

OUT = ROOT / "artifacts/tabpfn_small_architecture_d06"
REPORT = ROOT / "reports/tabpfn_small_architecture_d06"
TAGS = ("fold4", "fold0", "fold1", "fold2", "fold3")
NAMES = ("native", "native_shuffle", "transfer", "transfer_shuffle")


def outputs(tag, raw, ids, y, base):
    path = OUT / (tag + ".npz")
    meta = json.loads((REPORT / (tag + ".json")).read_text())
    assert sha256(path) == meta["sha256"]
    with np.load(path) as z:
        s, q, p = z["s"], z["q"], z["p"]
        t, expected = get_rows(tag)
        np.testing.assert_array_equal(q, expected)
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["support_ids"], ids[s])
        np.testing.assert_array_equal(z["labels"], y[s])
        assert len(np.unique(s)) == 2048 and np.isin(s, t).all()
        assert z["protocol"] == sha256(REPORT / "protocol.json")
        assert z["views"] == meta["default"]["views"] == meta["gn2p4bpt"]["views"]
    default, small = p.astype(float)

    def odds(x):
        return logit(np.clip(x, 1e-7, 1 - 1e-7))

    inc = odds(small) - odds(default)
    frame = raw.iloc[q]
    classes = pd.MultiIndex.from_arrays(
        [
            frame.HomePlanet.fillna("<missing>"),
            frame.CryoSleep.fillna("<missing>"),
            np.minimum((default * 10).astype(int), 9),
        ]
    )
    codes, _ = pd.factorize(classes, sort=True)
    order = np.arange(len(q))
    rng = np.random.default_rng(61731)
    for k in np.unique(codes):
        ix = np.flatnonzero(codes == k)
        if len(ix) > 1:
            keyed = rng.permutation(ix)
            order[keyed] = np.roll(keyed, int(rng.integers(1, len(ix))))
    np.testing.assert_array_equal(codes, codes[order])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(q)))
    result = np.stack(
        [
            default,
            small,
            expit(odds(default) + inc[order]),
            expit(odds(base[q]) + 0.25 * inc),
            expit(odds(base[q]) + 0.25 * inc[order]),
        ]
    )
    return q, result, int(np.sum(order != np.arange(len(q))))


def stats(y, base, p):
    return {
        k: comparison(y, p[0] if i < 2 else base, proba)
        for i, (k, proba) in enumerate(zip(NAMES, p[1:], strict=True))
    }


def evaluate(tags):
    ids, y, all_members, known, later = load_members()
    raw, labels, _, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    base = all_members.mean(0)
    p = np.full((5, len(y)), np.nan)
    study = dict(
        attribution="Built with PriorLabs-TabPFN",
        parents=MEMBERS,
        protocol=sha256(REPORT / "protocol.json"),
        folds={},
        shuffled_rows={},
        archive_hashes={},
    )
    for tag in tags:
        q, v, n_shuffled = outputs(tag, raw, ids, y, base)
        assert np.isnan(p[:, q]).all()
        p[:, q] = v
        study["folds"][tag] = stats(y[q], base[q], v)
        study["shuffled_rows"][tag] = n_shuffled
        study["archive_hashes"][tag] = sha256(OUT / (tag + ".npz"))
    matched = np.isfinite(p).all(0)
    assert np.all(known[matched]) and np.all(matched[later])
    for name, mask in (("overall", matched), ("later", later)):
        study[name] = stats(y[mask], base[: len(y)][mask], p[:, mask])
    total = study["overall"]
    real, sham = total["native"], total["native_shuffle"]
    x, c = total["transfer"], total["transfer_shuffle"]
    complete = len(tags) == 5
    if complete:
        np.testing.assert_array_equal(matched, known)
        pilot_path = REPORT / "screen.json"
        pilot = json.loads(pilot_path.read_text())
        for tag in TAGS[:2]:
            assert study["folds"][tag] == pilot["folds"][tag]
        study["screen_passed"] = pilot["screen_passed"]
        study["screen_sha256"] = sha256(pilot_path)
    else:
        study["screen_passed"] = (
            real["net"] > 0
            and real["after_log_loss"] < min(real["before_log_loss"], sham["after_log_loss"])
            or x["net"] > max(0, c["net"])
        )
    study["eligible"] = (
        complete
        and x["net"] > max(0, c["net"])
        and study["later"]["transfer"]["net"] >= 0
        and (real["net"] > 0 or real["after_log_loss"] < real["before_log_loss"])
    )
    dest = REPORT / ("results.json" if complete else "screen.json")
    dest.write_text(json.dumps(study, indent=2) + "\n")
    print(
        tags, study["overall"], "continue", study["screen_passed"], "eligible", study["eligible"], flush=True
    )


def export():
    summary = json.loads((REPORT / "results.json").read_text())
    assert summary["eligible"]
    ids, y, m, _, _ = load_members()
    raw, _, _, _ = load_manifest()
    q, p, _ = outputs("full", raw, ids, y, m.mean(0))
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    dest = OUT / "export"
    dest.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    np.savez_compressed(packet, ids=ids[q], members=m[:, q], default=p[0], small=p[1], weight=0.25, clip=1e-7)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        a, b, c = (
            logit(np.clip(v, z["clip"], 1 - z["clip"]))
            for v in (z["members"].mean(0), z["default"], z["small"])
        )
        score = expit(a + z["weight"] * (c - b))
    np.testing.assert_array_equal(score, p[3])
    csv = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[q], Transported=score >= 0.5)).to_csv(csv, index=False)
    out = validate_submission(csv, ROOT / "data/official/test.csv")
    out.update(packet=sha256(packet), reload_difference=0, results=sha256(REPORT / "results.json"))
    (REPORT / "export.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "export":
        export()
    else:
        evaluate(TAGS[:2] if mode == "screen" else TAGS)
