"""Evaluate global Causilo ensembles with the same released local adjustments."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison, load_test, load_validation
from experiments.causilo_seed_base_d03.run import score
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

NAME = "causilo_native_eight_d03"
VERSION = "rank_first_native_eight_causilo"
OUT, REPORT = ART / NAME, ROOT / "reports" / NAME


def predict(factory, name, x, y, groups, ids, train, ask, *, directory=OUT, paired_targets=False):
    assert not np.intersect1d(groups[train],groups[ask]).size
    archive = directory / f"{name}.npz"
    if not archive.exists():
        start = time.monotonic()
        model = factory() if paired_targets else factory().set_params(mode=None, n_estimators=8)
        labels = 1-y[train] if paired_targets else y[train]
        model.fit(x.iloc[train],labels)
        np.testing.assert_array_equal(model.classes_, [0,1])
        # Class zero under the reversed encoding is Transported=True.
        p = model.predict_proba(x.iloc[ask])[:,0 if paired_targets else 1]
        assert np.isfinite(p).all()
        tmp = archive.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[ask], train=train, p=p)
        tmp.replace(archive)
        print(name, len(ask), round(time.monotonic()-start, 1), flush=True)
    with np.load(archive) as z:
        np.testing.assert_array_equal(z["ids"], ids[ask])
        np.testing.assert_array_equal(z["train"], train)
        return z["p"]


def main(paired_targets=False):
    tag = "causilo_paired_target_views_d03" if paired_targets else NAME
    version = "rank_first_causilo_paired_target_views" if paired_targets else VERSION
    directory, report = ART / tag, ROOT / "reports" / tag
    directory.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    x, y, group, ids = load_manifest()
    original_ids, target, parent, known, late = load_four_member()
    np.testing.assert_array_equal(ids, original_ids)
    np.testing.assert_array_equal(y, target)
    n = len(y)
    ordinary, full, local, fold = load_validation(ids, y, known)
    tordinary, tfull, tlocal = load_test(ids,n)
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as earlier:
        np.testing.assert_array_equal(earlier["ids"],ids)
        votes = earlier["parent"]
    with np.load(ART / "causilo_cluster_context_d02/aligned.npz") as one, np.load(
            ART / "proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as src:
        training_parts = (votes[:n],one["conditioned"],one["original"],local,ordinary)
        test_parts = (votes[n:],src["cluster1"],src["ordinary1"],tlocal,tordinary)
    # The two official ordinary-context arrays were frozen in float32 on test rows.
    np.testing.assert_array_equal(score(full,*training_parts)[known],parent[:n][known])
    np.testing.assert_array_equal(score(tfull,*test_parts),parent[n:])
    with np.load(DESIGN / "design.npz") as z:
        reserved = z["reserved"][:n]
    factory = model_factory("causilo_full")
    revised = np.full(len(ids),np.nan)
    evidence = dict(reference=59260190, settings=dict(seed=441, members=8, device="cpu", maximum_context=None),
                    method="Change only the global Causilo from its four native ensemble members to eight. Use "
                           "the same full training pool and the original legacy vote and local correction.",
                    status="running", folds={})
    if paired_targets:
        evidence.update(method="Each of the four original feature views sees both binary target encodings. "
                               "Average the original four-member probability and the reverse-encoded probability "
                               "after mapping both back to Transported=True, then replay the original downstream model.",
                        proper_score_control={}, settings=dict(seed=441, members_per_fit=4, encodings=2, maximum_context=None))
    for k in (4,0,1,2,3,"full"):
        if k == "full":
            train, ask = np.arange(n), np.arange(n,len(ids))
            parts = test_parts
        else:
            train = np.flatnonzero(~reserved & (fold != k))
            ask = np.flatnonzero(known & (fold == k))
            parts = tuple(a[ask] for a in training_parts)
        native = predict(factory, str(k), x, y, group, ids, train, ask,
                         directory=directory, paired_targets=paired_targets).astype(float)
        ordinary_p = tfull if k == "full" else full[ask]
        base = (ordinary_p.astype(float) + native) / 2 if paired_targets else native
        revised[ask] = score(base, *parts)
        if k == "full":
            freeze(ids[ask], parent[ask], base, parts, revised[ask], evidence, version=version,
                   raw_pair=(ordinary_p, native) if paired_targets else None)
            evidence["status"] = "exported"
        else:
            evidence["folds"][k] = comparison(y[ask],parent[ask],revised[ask])
            if paired_targets:
                evidence["proper_score_control"][k] = comparison(y[ask], ordinary_p, base)
            scored = np.isfinite(revised[:n])
            totals = comparison(y[scored],parent[:n][scored],revised[:n][scored])
            evidence["validation"] = totals
            print(k, totals["net"], flush=True)
            if k == 0 and totals["net"] < -4:
                evidence["status"] = "stopped_after_pilot"
            if k == 3:
                np.testing.assert_array_equal(known,scored)
                evidence["later"] = comparison(y[late], parent[:n][late], revised[:n][late])
                if totals["net"] <= 0:
                    evidence["status"] = "finished_validation"
        (report / "results.json").write_text(json.dumps(evidence, indent=2)+"\n")
        if evidence["status"] != "running":
            break


def freeze(ids, parent, base, parts, p, evidence, *, version=VERSION, raw_pair=None):
    name = "proposal_" + version
    a, r = ART / name, ROOT / "reports" / name
    for folder in (a,r):
        folder.mkdir(exist_ok=True)
    packet = a / "prediction_packet.npz"
    keys = ("vote","cluster1","ordinary1","cluster4","ordinary4")
    if not packet.exists():
        sources = {"eight":base} if raw_pair is None else {"ordinary":raw_pair[0], "mirrored":raw_pair[1]}
        np.savez_compressed(packet, ids=ids, **sources, **dict(zip(keys,parts)))
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        checked = z["eight"] if raw_pair is None else (z["ordinary"].astype(float) + z["mirrored"])/2
        np.testing.assert_array_equal(base, checked)
        restored = score(checked, *(z[k] for k in keys))
    np.testing.assert_array_equal(restored,p)
    csv = a / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=p, reload_probability=restored)).to_csv(
        a / "test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv, ROOT/"data/official/test.csv"), version=version, training_rows=8693,
                    model_sha256=sha256(packet), reload_difference=0, changed=int(np.sum((parent>=.5)!=(p>=.5))))
    for folder in (a,r):
        for filename, content in (("manifest",manifest),("selection",dict(evidence,version=version,status="fitted"))):
            (folder / f"{filename}.json").write_text(json.dumps(content,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-targets", action="store_true", help="Cross every feature view with both binary target encodings.")
    options = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main(options.paired_targets)
