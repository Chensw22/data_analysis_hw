"""Compare held predictions, qualify the prespecified adjustment and replay full-test probabilities."""

import json
import sys

import numpy as np
import pandas as pd

from readout import ROOT, OUT, REPORT, ARMS, SCOPES, saved, sha256
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import validate_submission

WEIGHT = 0.25
CLIP = 1e-7


def read(tag, ids, y):
    path = saved(tag)
    with np.load(path) as z:
        t, q = get_rows(tag)
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("scopes", SCOPES),
            ("arms", ARMS),
            ("support_labels", y[z["s"]]),
            ("protocol", sha256(REPORT / "protocol.json")),
            ("encoder", sha256(REPORT / f"{tag}_encoder.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    assert sha256(path) == json.loads((REPORT / f"{tag}_readout.json").read_text())["sha256"]
    assert p.shape == (2, 3, len(q)) and np.isfinite(p).all()
    return q, p


def evaluate(y, base, p):
    results = {}
    for i, name in enumerate(SCOPES):
        raw, semantic, shuffled = p[i]
        real, control = (replay(base, raw, a, WEIGHT, CLIP) for a in (semantic, shuffled))
        results[name] = dict(
            raw_vs_reference=comparison(y, base, raw),
            native=comparison(y, raw, semantic),
            native_control=comparison(y, raw, shuffled),
            transfer=comparison(y, base, real),
            control=comparison(y, base, control),
            transfer_real_vs_control=comparison(y, control, real),
        )
    results["training_size"] = {name: comparison(y, p[0, i], p[1, i]) for i, name in enumerate(ARMS)}
    real = [replay(base, *p[i, :2], WEIGHT, CLIP) for i in range(len(SCOPES))]
    results["training_size"]["transferred"] = comparison(y, *real)
    return results


def summarize():
    ids, y, members, known, late = load_members()
    base = members.mean(0)
    p = np.full((2, 3, len(y)), np.nan)
    report = dict(parents=MEMBERS, weight=WEIGHT, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        q, fold = read(f"fold{k}", ids, y)
        assert np.isnan(p[:, :, q]).all() and known[q].all()
        p[:, :, q] = fold
        report["folds"][k] = evaluate(y[q], base[q], fold)
    np.testing.assert_array_equal(np.isfinite(p).all(axis=(0, 1)), known)
    for label, mask in (("overall", known), ("later", late)):
        report[label] = evaluate(y[mask], base[: len(y)][mask], p[:, :, mask])
    main = report["overall"]["all_training"]
    native = main["native"]
    eligible = (
        main["transfer"]["net"] > max(0, main["control"]["net"])
        and report["later"]["all_training"]["transfer"]["net"] >= 0
        and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"])
    )
    report["eligible"] = bool(eligible)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "all_training",
        main,
        "later",
        report["later"]["all_training"]["transfer"],
        "eligible",
        eligible,
        flush=True,
    )
    return eligible


def export():
    summary = json.loads((REPORT / "results.json").read_text())
    assert summary["eligible"]
    ids, y, members, _, _ = load_members()
    q, p = read("full", ids, y)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    base = members[:, q].mean(0)
    raw, semantic = p[1, :2]
    score = replay(base, raw, semantic, WEIGHT, CLIP)
    directory = OUT / "export"
    directory.mkdir(exist_ok=True)
    packet = directory / "prediction_packet.npz"
    np.savez_compressed(
        packet, ids=ids[q], members=members[:, q], raw=raw, semantic=semantic, weight=WEIGHT, clip=CLIP
    )
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids[q], z["ids"])
        restored = replay(z["members"].mean(0), z["raw"], z["semantic"], z["weight"].item(), z["clip"].item())
    np.testing.assert_array_equal(score, restored)
    csv = directory / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[q], Transported=score >= 0.5)).to_csv(csv, index=False)
    manifest = validate_submission(csv, ROOT / "data/official/test.csv")
    ref = sha256(REPORT / "results.json")
    manifest.update(
        parents=MEMBERS,
        weight=WEIGHT,
        packet_sha256=sha256(packet),
        history_sha256=ref,
        inputs_sha256=sha256(saved("full")),
        reload_difference=0,
        changed=int(((base >= 0.5) != (score >= 0.5)).sum()),
        csv=str(csv.relative_to(ROOT)),
    )
    (REPORT / "full_export.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    else:
        summarize()
