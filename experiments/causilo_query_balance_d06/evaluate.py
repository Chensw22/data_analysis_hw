"""Read all archived regional integer counts and native probabilities, including the exploratory CSV."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission

NAME = "causilo_query_balance_d06"
OUT, REPORT = ROOT / "artifacts" / NAME, ROOT / "reports" / NAME
ARMS = ("uniform", "balanced", "shuffled")


def read(tag, ids, y):
    t, q = get_rows(tag)
    src = OUT / (tag + ".npz")
    with np.load(src) as z:
        for k, v in (("q", q), ("ids", ids[q]), ("t", t), ("protocol", sha256(REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[k], v)
        p, route, inputs = z["p"], z["route"], z["inputs"]
    assert p.shape == (3, len(q)) and np.isfinite(p).all()
    ordinary = np.full(len(q), np.nan)
    region = []
    for c in range(6):
        mask = route == c
        prior = ROOT / "artifacts/causilo_four_member_context_d02" / f"{tag}_cluster{c}.npz"
        with np.load(prior) as z:
            s = z["train"]
            np.testing.assert_array_equal(z["query"], q[mask])
            ordinary[mask] = z["p"]
        outcome = dict(rows=int(mask.sum()))
        all_counts = []
        for i, name in enumerate(ARMS):
            path = OUT / f"{tag}_{c}_{name}.npz"
            assert sha256(path) == inputs[c * 3 + i]
            with np.load(path) as z:
                for k, v in (
                    ("s", s),
                    ("labels", y[s]),
                    ("q", q[mask]),
                    ("ids", ids[q[mask]]),
                    ("ordinary", sha256(prior)),
                    ("p", p[i, mask]),
                ):
                    np.testing.assert_array_equal(z[k], v)
                w = z["counts"]
                assert w.shape == (2048,) and w.sum() == 4096 and (w >= 1).all()
                all_counts.append(w)
                outcome[name] = dict(
                    moment_gap=float(z["gap"]) if mask.any() else None,
                    max_copies=int(w.max()),
                    one_copy=int(np.sum(w == 1)),
                    effective_sample_size=float(w.sum() ** 2 / (w @ w)),
                    seconds=float(z["seconds"]),
                    max_rss_mib=float(z["rss_mib"]),
                )
        np.testing.assert_array_equal(all_counts[0], np.full(2048, 2))
        np.testing.assert_array_equal(np.sort(all_counts[1]), np.sort(all_counts[2]))
        np.testing.assert_array_equal(
            np.bincount(y[s], weights=all_counts[1]), np.bincount(y[s], weights=all_counts[2])
        )
        region.append(outcome)
    assert np.isfinite(ordinary).all()
    return q, np.vstack([p, ordinary]), region


def metrics(y, parent, p):
    b, real, control, ordinary = p
    return dict(
        uniform_vs_one_copy=comparison(y, ordinary, b),
        balanced_native=comparison(y, b, real),
        shuffled_native=comparison(y, b, control),
        balanced_vs_shuffled=comparison(y, control, real),
        balanced_transfer=comparison(y, parent, replay(parent, b, real, 0.25, 1e-7)),
        shuffled_transfer=comparison(y, parent, replay(parent, b, control, 0.25, 1e-7)),
    )


def balance(region):
    valid = [a for v in region.values() for a in v if a["rows"]]
    denom = sum(a["rows"] for a in valid)
    return dict(
        regions=len(valid),
        query_rows=denom,
        mean_gap={n: sum(a["rows"] * a[n]["moment_gap"] for a in valid) / denom for n in ARMS},
        closer_than_both=int(
            sum(
                a["balanced"]["moment_gap"] < min(a[k]["moment_gap"] for k in ("uniform", "shuffled"))
                for a in valid
            )
        ),
    )


def history(tags):
    ids, y, m, known, later = load_members()
    base = m.mean(0)
    pred = np.full((4, len(y)), np.nan)
    out = dict(protocol=sha256(REPORT / "protocol.json"), references=MEMBERS, regions={}, folds={})
    for tag in tags:
        q, sc, region = read(tag, ids, y)
        assert np.isnan(pred[:, q]).all()
        pred[:, q] = sc
        out["folds"][tag] = metrics(y[q], base[q], sc)
        out["regions"][tag] = region
    got = np.isfinite(pred).all(0)
    if len(tags) == 5:
        np.testing.assert_array_equal(got, known)
    for name, mask in (("overall", got), ("later", later)):
        assert got[mask].all()
        out[name] = metrics(y[mask], base[: len(y)][mask], pred[:, mask])
    out["balance"] = balance(out["regions"])
    allr = out["overall"]
    nat = allr["balanced_native"]
    out["eligible"] = (
        len(tags) == 5
        and allr["balanced_transfer"]["net"] > max(0, allr["shuffled_transfer"]["net"])
        and out["later"]["balanced_transfer"]["net"] >= 0
        and (nat["net"] > 0 or nat["after_log_loss"] < nat["before_log_loss"])
    )
    dest = REPORT / ("results.json" if len(tags) == 5 else "pilot.json")
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(dest.name, out["balance"], allr["balanced_transfer"], out["eligible"], flush=True)


def export():
    report = json.loads((REPORT / "results.json").read_text())
    ids, y, m, _, _ = load_members()
    q, p, region = read("full", ids, y)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    counts = balance({"full": region})
    dest = OUT / "exploration"
    dest.mkdir(exist_ok=True)
    packet = dest / "native_predictions.npz"
    np.savez_compressed(
        packet, ids=ids[q], members=m[:, q], uniform=p[0], balanced=p[1], shuffled=p[2], one=p[3], weight=0.25
    )
    base = m[:, q].mean(0)
    transfer = replay(base, p[0], p[1], 0.25, 1e-7)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids[q], z["ids"])
        rebuilt = replay(z["members"].mean(0), z["uniform"], z["balanced"], z["weight"].item(), 1e-7)
    np.testing.assert_array_equal(rebuilt, transfer)
    csv = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[q], Transported=transfer >= 0.5)).to_csv(csv, index=False)
    pd.DataFrame(
        dict(
            PassengerId=ids[q],
            four_model_mean=base,
            one_copy=p[3],
            uniform=p[0],
            balanced=p[1],
            shuffled=p[2],
            probability=transfer,
        )
    ).to_csv(dest / "test_probabilities.csv", index=False)
    manifest = validate_submission(csv, ROOT / "data/official/test.csv")
    dup = []
    for receipt in (ROOT / "reports").glob("*/online_attempts/*.json"):
        record = json.loads(receipt.read_text())
        if record.get("file_sha256") == manifest["sha256"]:
            dup.append(str(record.get("submission_ref")))
    manifest.update(
        reload_difference=0,
        eligible=report["eligible"],
        matches_scored=sorted(set(dup)),
        balance=counts,
        history=sha256(REPORT / "results.json"),
        packet_sha256=sha256(packet),
        csv=str(csv.relative_to(ROOT)),
        corrected_test_labels_known=False,
        changes_from_four_mean=int(((base >= 0.5) != (transfer >= 0.5)).sum()),
        primary_vs_members={
            n: int(((v >= 0.5) != (transfer >= 0.5)).sum()) for n, v in zip(MEMBERS, m[:, q], strict=True)
        },
    )
    (REPORT / "full_export.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["full"]:
        export()
    else:
        history(sys.argv[1:] or [f"fold{i}" for i in range(5)])
