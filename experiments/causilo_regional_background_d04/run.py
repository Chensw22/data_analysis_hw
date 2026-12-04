"""Use a class-matched background sample inside each scored regional context."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_eight_region

NAME = "causilo_regional_background_d04"
CACHE = ART / NAME
REPORT = ROOT / "reports" / NAME
FOUR = ART / "causilo_four_member_context_d02"
EIGHT = ART / "causilo_eight_context_members_d03"
DESIGN = ART / "dec02_three_action_repair_policy/design.npz"
VERSION = "rank_first_class_matched_regional_background"


def context(tag, cluster, y):
    name = f"{tag}_cluster{cluster}.npz"
    with np.load(DESIGN) as archive:
        pool = np.arange(len(y))
        if tag != "full":
            k = int(tag.removeprefix("fold"))
            pool = pool[(~archive["reserved"][:len(y)]) & (archive["folds"][0, :len(y)] != k)]
        groups = archive["group"]
    with np.load(FOUR / name) as four, np.load(EIGHT / name) as eight:
        local, q = four["train"], four["query"]
        assert eight["source_sha256"].item() == sha256(FOUR / name)
        np.testing.assert_array_equal(q, eight["q"])
        old = eight["p"].astype(float)
    assert len(np.unique(local)) == 2048 and np.isin(local, pool).all()
    assert not np.intersect1d(groups[pool], groups[q]).size
    rng = np.random.default_rng(441 + cluster)
    dropped = rng.choice(local, 512, replace=False)
    outside = np.setdiff1d(pool, local)
    added = [rng.choice(outside[y[outside] == label], np.sum(y[dropped] == label), replace=False)
             for label in (0, 1)]
    selected = np.sort(np.concatenate([np.setdiff1d(local, dropped), *added]))
    assert len(np.unique(selected)) == 2048 and len(np.intersect1d(local, selected)) == 1536
    np.testing.assert_array_equal(np.bincount(y[selected]), np.bincount(y[local]))
    return selected, q, old


def fit(tag, cluster):
    import torch
    from experiments.causilo_cluster_context_d02.run import CausiloClassifier, RELEASE
    from experiments.lightpfn_d02.run import load_manifest
    torch.set_num_threads(2)
    x, y, _, ids = load_manifest()
    support, q, _ = context(tag, cluster, y)
    p = np.empty(len(q))
    if len(q):
        model = CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors", device="cpu",
                                  n_estimators=8, random_state=441, max_context=2048, use_kv_cache=True)
        model.fit(x.iloc[support], y[support])
        for i in range(0, len(q), 64):
            p[i:i+64] = model.predict_proba(x.iloc[q[i:i+64]])[:, 1]
    assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    path = CACHE / f"{tag}_{cluster}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, support=ids[support], labels=y[support], query=ids[q], p=p)
    tmp.replace(path)


def forecast(tag, ids, y, champion):
    old, new = (np.full(len(ids), np.nan) for _ in range(2))
    for c in range(6):
        support, q, native = context(tag, c, y)
        path = CACHE / f"{tag}_{c}.npz"
        if not path.exists():
            with (ART/"causilo_regional_fit.lock").open("a") as slot:
                fcntl.flock(slot, fcntl.LOCK_EX)
                subprocess.run([str(ROOT/".venv-mitra/bin/python"), "-Bu", __file__, tag, str(c)], check=True)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["support"], ids[support])
            np.testing.assert_array_equal(z["labels"], y[support])
            np.testing.assert_array_equal(z["query"], ids[q])
            assert np.isnan(new[q]).all()
            old[q], new[q] = native, z["p"]
    q = np.flatnonzero(np.isfinite(new))
    return q, old[q], new[q], replay(champion[q], old[q], new[q], .5, 1e-7)


def freeze(ids, parent, old, new, score, report, *, version=VERSION, weight=.5, clip=1e-7):
    import pandas as pd
    name = "proposal_" + version
    dest, signed = ART/name, ROOT/"reports"/name
    for folder in (dest, signed):
        folder.mkdir(exist_ok=True)
    packet = dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=parent, old=old, new=new, weight=weight, clip=clip)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        restored = replay(z["parent"], z["old"], z["new"], z["weight"].item(), z["clip"].item())
    np.testing.assert_array_equal(restored, score)
    csv = dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=score>=.5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=score, reload_probability=restored)).to_csv(
        dest/"test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT/"data/official/test.csv"), version=version,
                    training_rows=8693, model_sha256=sha256(packet), reload_difference=0,
                    changed=int(((parent>=.5)!=(score>=.5)).sum()))
    for folder in (dest, signed):
        for filename, contents in (("manifest",manifest), ("selection",dict(report,version=version))):
            (folder/f"{filename}.json").write_text(json.dumps(contents, indent=2)+"\n")


def run():
    ids, y, champion, known, late = load_eight_region()
    n = len(y)
    raw, background, oof = (np.full(n, np.nan) for _ in range(3))
    report = dict(reference=59325896, folds={}, method="Within each fixed cluster replace a uniform 512 of "
                  "its 2048 examples by equally many outside examples of each observed training class. "
                  "Keep the other 1536, the eight native views, query routing and ordinary control fixed.")
    for k in (4, 0, 1, 2, 3):
        q, prev, updated, pred = forecast(f"fold{k}", ids, y, champion)
        with np.load(DESIGN) as design:
            np.testing.assert_array_equal(q, np.flatnonzero(known & (design["folds"][0,:n] == k)))
        raw[q], background[q], oof[q] = prev, updated, pred
        obs = np.isfinite(oof)
        report["folds"][k] = comparison(y[q], champion[q], pred)
        report["overall"] = comparison(y[obs], champion[:n][obs], oof[obs])
        report["later"] = comparison(y[late], champion[:n][late], oof[late])
        report["native"] = comparison(y[obs], raw[obs], background[obs])
        retire = (k == 0 and max(report[s]["net"] for s in ("native","overall")) <= 0)
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            retire = report["overall"]["net"] <= 0
        report["status"] = "retired" if retire else ("eligible" if k == 3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k, report["overall"]["net"], report["status"], flush=True)
        if retire:
            return
    q, prev, updated, pred = forecast("full", ids, y, champion)
    np.testing.assert_array_equal(q, np.arange(n,len(ids)))
    freeze(ids[q], champion[q], prev, updated, pred, report)


def transfer_to_crossed():
    from scored_context_incumbent import load_crossed_region, representation_contexts
    info = json.loads((REPORT/"results.json").read_text())
    if info["status"] != "eligible":
        return
    ids, y, parent, known, late = load_eight_region()
    _, _, crossed, _, _ = load_crossed_region()
    n = len(y)
    coupled = np.full(len(ids), np.nan)
    for k, (q, ordinary, learned) in enumerate(representation_contexts(ids,n,known)):
        tag = "full" if k == 5 else f"fold{k}"
        assert all((CACHE/f"{tag}_{c}.npz").exists() for c in range(6))
        rows, _, _, adjusted = forecast(tag, ids, y, parent)
        np.testing.assert_array_equal(rows, q)
        np.testing.assert_array_equal(replay(parent[q],ordinary,learned,.5,1e-7),crossed[q])
        coupled[q] = replay(adjusted,ordinary,learned,.5,1e-7)
    report = dict(reference=59326492, original_report=sha256(REPORT/"results.json"),
                  method="Apply the scored four-view TabICL representation correction to the fitted "
                         "class-matched background forecast, leaving its component strengths fixed.")
    for name,m in (("all",known),("later",late)):
        report[name]=comparison(y[m],crossed[:n][m],coupled[:n][m])
    report["changed_vs_59326492"]=int(((coupled[n:]>=.5)!=(crossed[n:]>=.5)).sum())
    report["eligible"]=report["all"]["net"]>0 and report["changed_vs_59326492"]>0
    (REPORT/"crossed.json").write_text(json.dumps(report,indent=2)+"\n")
    if report["eligible"]:
        freeze(ids[q],adjusted,ordinary,learned,coupled[q],report,version="rank_first_crossed_regional_background")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        if sys.argv[1:] == ["--crossed"]:
            transfer_to_crossed()
        elif len(sys.argv) == 3:
            fit(sys.argv[1], int(sys.argv[2]))
        else:
            run()
