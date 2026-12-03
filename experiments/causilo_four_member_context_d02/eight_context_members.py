"""Replace the scored four-member regional and ordinary Causilo forecasts by eight-member fits."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_four_member_context_d02 import run as four
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

TAG = "causilo_eight_context_members_d03"
VERSION = "rank_first_eight_member_context"
OUT, REPORT = ART / TAG, ROOT / "reports" / TAG


def predict(name, features, labels, groups, ids, allowed):
    source = four.OUT / f"{name}.npz"
    with np.load(source) as old:
        train, query, old_p = old["train"],old["query"],old["p"]
    assert np.isin(train,allowed).all() and not np.intersect1d(groups[train],groups[query]).size
    limited = not name.endswith("_ordinary")
    if limited:
        assert len(np.unique(train))==len(train)==2048
    else:
        np.testing.assert_array_equal(allowed,train)
    path = OUT / f"{name}.npz"
    if not path.exists():
        p = np.empty(0)
        if len(query):
            start = time.monotonic()
            model = four.CausiloClassifier(checkpoint_path=four.RELEASE/"model.safetensors",device="cpu",
                                           n_estimators=8,random_state=441,max_context=2048,use_kv_cache=True)
            model.fit(features.iloc[train],labels[train])
            p = np.concatenate([model.predict_proba(features.iloc[chunk])[:,1]
                                for chunk in np.array_split(query,(len(query)+63)//64)])
            print(name,len(query),round(time.monotonic()-start,1),flush=True)
        assert np.isfinite(p).all()
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,q=query,ids=ids[query],source_sha256=sha256(source),p=p)
        tmp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["q"],query)
        np.testing.assert_array_equal(z["ids"],ids[query])
        assert z["source_sha256"].item()==sha256(source)
        return query,old_p,z["p"]


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids,y,parent,known,late = load_four_member()
    features,labels,groups,roster = four.load_manifest()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(labels,y)
    n = len(y)
    with np.load(four.BANK/"design.npz") as z:
        fold,reserved = z["folds"][0,:n],z["reserved"][:n]
    before_region,after_region = np.full(n,np.nan),np.full(n,np.nan)
    proposal = np.full(n,np.nan)
    report = dict(reference=59260190, method="Replace only the regional-minus-ordinary log-odds difference "
                  "in the scored four-member model. New local and ordinary models both use eight native "
                  "Causilo members and the same 2,048-passenger context limit, seed and routing.",
                  status="running",folds={})
    for k in (4,0,1,2,3,"full"):
        if k == "full":
            tag,allowed,queries = "full",np.arange(n),np.arange(n,len(ids))
        else:
            tag = f"fold{k}"
            allowed = np.flatnonzero(~reserved & (fold!=k))
            queries = np.flatnonzero(known & (fold==k))
        rows,old_ordinary,ordinary = predict(tag+"_ordinary",features,labels,groups,ids,allowed)
        np.testing.assert_array_equal(rows,queries)
        old_local,local = np.full(len(rows),np.nan),np.full(len(rows),np.nan)
        for region in range(6):
            q,before,after = predict(f"{tag}_cluster{region}",features,labels,groups,ids,allowed)
            ix = np.searchsorted(rows,q)
            np.testing.assert_array_equal(rows[ix],q)
            assert np.isnan(local[ix]).all()
            old_local[ix],local[ix] = before,after
        assert np.isfinite(local).all()
        update = four.replacement(parent[rows],local,ordinary,old_local,old_ordinary)
        if k == "full":
            freeze(ids[rows],parent[rows],local,ordinary,old_local,old_ordinary,update,report)
            report["status"]="exported"
        else:
            before_region[rows],after_region[rows],proposal[rows] = old_local,local,update
            observed = np.isfinite(proposal)
            report["folds"][k] = comparison(y[rows],parent[rows],update)
            report["all"] = comparison(y[observed],parent[:n][observed],proposal[observed])
            report["native_local"] = comparison(y[observed],before_region[observed],after_region[observed])
            print(tag,report["all"]["net"],report["native_local"]["net"],flush=True)
            if k==0 and report["all"]["net"] < -4:
                report["status"]="stopped_after_pilot"
            if k==3:
                np.testing.assert_array_equal(observed,known)
                report["later"] = comparison(y[late],parent[:n][late],proposal[late])
                if report["all"]["net"] <= 0:
                    report["status"]="finished_validation"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["status"] != "running":
            break


def freeze(ids,parent,local,ordinary,old_local,old_ordinary,p,report):
    folder,signed = ART/("proposal_"+VERSION),ROOT/"reports"/("proposal_"+VERSION)
    for dest in (folder,signed):
        dest.mkdir(exist_ok=True)
    packet = folder/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,parent=parent,local=local,ordinary=ordinary,
                            old_local=old_local,old_ordinary=old_ordinary)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        restored = four.replacement(z["parent"],z["local"],z["ordinary"],z["old_local"],z["old_ordinary"])
    np.testing.assert_array_equal(p,restored)
    csv = folder/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids,probability=p,reload_probability=restored)).to_csv(
        folder/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=8693,
                    model_sha256=sha256(packet),reload_difference=0,changed=int(np.sum((parent>=.5)!=(p>=.5))))
    for dest in (folder,signed):
        for name,value in (("manifest",manifest),("selection",dict(report,version=VERSION,status="fitted"))):
            (dest/f"{name}.json").write_text(json.dumps(value,indent=2)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
