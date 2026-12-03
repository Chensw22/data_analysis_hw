"""Run four native TabICLv2 views on each of the original ordinary and local supports."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_cluster_context_d02.run import OUT as PREVIOUS, WEIGHT, TabICLClassifier, load_manifest, sha, torch
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import metrics, replay
from kaggle_workflow import validate_submission
from scored_context_incumbent import ART, load_four_member

VERSION = "rank_first_four_view_tabicl"
TAG = "tabicl_four_view_d03"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG
CLIP = 1e-7


def predict(tag, x, y, groups, ids, device, *, members=4, output_dir=OUT):
    source = PREVIOUS / f"{tag}.npz"
    dest = output_dir / f"{tag}.npz"
    if members != 4 and output_dir.resolve() == OUT.resolve():
        raise ValueError("The four-member directory is reserved for four-member results.")
    with np.load(source) as original:
        train, query = original["support"], original["ask"]
        np.testing.assert_array_equal(ids[train], original["support_ids"])
        np.testing.assert_array_equal(ids[query], original["query_ids"])
        np.testing.assert_array_equal(y[train], original["support_labels"])
        assert len(np.unique(train)) == 2048 and not np.intersect1d(groups[train],groups[query]).size
    source_hash = sha(source)
    if dest.exists():
        with np.load(dest) as saved:
            assert saved["source_hash"].item() == source_hash and saved["device"].item() == device
            assert (int(saved["members"]) if "members" in saved else 4) == members
            np.testing.assert_array_equal(saved["query"], query)
            return query, saved["p"]
    start = time.monotonic()
    p = np.empty(0, dtype=float)
    if len(query):
        model = TabICLClassifier(n_estimators=members, model_path=WEIGHT, checkpoint_version=WEIGHT.name,
                                 allow_auto_download=False, device=device, batch_size=1, random_state=441,
                                 n_jobs=1, kv_cache=False, use_amp=False, use_fa3=False)
        model.fit(x.iloc[train], y[train])
        np.testing.assert_array_equal(model.classes_, [0,1])
        p = model.predict_proba(x.iloc[query])[:,1].astype(float)
        assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, query=query, p=p, source_hash=source_hash, device=device, members=members)
    tmp.replace(dest)
    print(tag, len(query), round(time.monotonic()-start,1), flush=True)
    return query, p


def run():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    x, y, groups, ids = load_manifest()
    original_ids, original_y, parent, known, late = load_four_member()
    np.testing.assert_array_equal(ids,original_ids)
    np.testing.assert_array_equal(y,original_y)
    assert sha(WEIGHT) == "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    for column in x.select_dtypes(include=["string","object"]).columns:
        x[column] = x[column].astype(object).where(x[column].notna(), np.nan)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    n = len(y)
    revised = np.full(len(ids), np.nan)
    evidence = dict(reference=59260190, members=4, device=device, folds={}, status="running",
                    method="Four native TabICLv2 ensemble views with identical 2,048-person supports in the "
                           "ordinary and six regional models. Add half their local minus ordinary log odds.")
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        rows, ordinary = predict(f"{tag}_ordinary",x,y,groups,ids,device)
        local = np.full(len(rows), np.nan)
        for region in range(6):
            q,p = predict(f"{tag}_cluster{region}",x,y,groups,ids,device)
            pos = np.searchsorted(rows,q)
            np.testing.assert_array_equal(rows[pos],q)
            assert np.isnan(local[pos]).all()
            local[pos] = p
        assert np.isfinite(local).all()
        revised[rows] = replay(parent[rows],ordinary,local,.5,CLIP)
        if tag == "full":
            np.testing.assert_array_equal(rows, np.arange(n,len(ids)))
            freeze(ids[n:], parent[n:], ordinary, local, revised[n:], evidence)
            evidence["status"] = "exported"
        else:
            mask = np.isin(np.arange(n), rows)
            evidence["folds"][tag] = metrics(y, parent[:n], revised[:n], mask)
            scored = np.isfinite(revised[:n])
            evidence["evaluated"] = metrics(y, parent[:n], revised[:n], scored)
            current = evidence["evaluated"]
            if tag == "fold0" and current["fixed"] + 4 < current["harmed"]:
                evidence["status"] = "stopped_after_pilot"
            if tag == "fold3":
                np.testing.assert_array_equal(scored, known)
                evidence["later"] = metrics(y, parent[:n], revised[:n], late)
                if current["fixed"] <= current["harmed"]:
                    evidence["status"] = "finished_validation"
            print(tag, current, flush=True)
        (REPORT / "results.json").write_text(json.dumps(evidence, indent=2)+"\n")
        if evidence["status"] != "running":
            break


def freeze(ids, parent, ordinary, local, p, evidence):
    name = "proposal_" + VERSION
    dest, signed = ART / name, ROOT / "reports" / name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    if not packet.is_file():
        np.savez_compressed(packet, ids=ids, parent=parent, ordinary=ordinary, local=local)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        restored = replay(z["parent"],z["ordinary"],z["local"],.5,CLIP)
    np.testing.assert_array_equal(p,restored)
    csv = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=p, reload_probability=restored)).to_csv(
        dest / "test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"), version=VERSION,
                    training_rows=8693, changed=int(np.sum((p>=.5)!=(parent>=.5))),
                    model_sha256=sha(packet),reload_difference=0)
    for folder in (dest,signed):
        for name, item in (("manifest",manifest),("selection",dict(version=VERSION,**evidence,status_at_export="fitted"))):
            (folder / f"{name}.json").write_text(json.dumps(item,indent=2)+"\n")


if __name__ == "__main__":
    run()
