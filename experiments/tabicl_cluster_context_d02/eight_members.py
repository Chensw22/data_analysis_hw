"""Compare eight versus four TabICL ensemble members on identical frozen supports."""
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_cluster_context_d02 import four_members as four
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import metrics,replay
from scored_context_incumbent import load_four_member,verified_packet
from kaggle_workflow import sha256,validate_submission

OUT = four.ART/"tabicl_eight_view_d03"
REPORT = ROOT/"reports/tabicl_eight_view_d03"
VERSION = "rank_first_eight_view_tabicl"
CLIP = 1e-7


def forecast(tag, rows, x, y, groups, ids, parent):
    matrices = {}
    for count in (4,8):
        def read(part):
            key = tag+"_"+part
            if count == 4:
                cache = four.OUT/f"{key}.npz"
                assert cache.is_file()
            return four.predict(key,x,y,groups,ids,"cpu",members=count,output_dir=four.OUT if count==4 else OUT)

        q, ordinary = read("ordinary")
        np.testing.assert_array_equal(q,rows)
        local = np.full(len(rows),np.nan)
        for c in range(6):
            q,p = read(f"cluster{c}")
            ix = np.searchsorted(rows,q)
            np.testing.assert_array_equal(rows[ix],q)
            assert np.isnan(local[ix]).all()
            local[ix] = p
        assert np.isfinite(local).all()
        matrices[count] = (ordinary,local,replay(parent[rows],ordinary,local,.5,CLIP))
    return matrices


def paired(y,base,four_scores,eight_scores,scope):
    res = dict(vs_59260190=metrics(y,base,eight_scores,scope),vs_59295372=metrics(y,four_scores,eight_scores,scope))
    base_good, prev_good, good = [(v[scope]>=.5)==y[scope] for v in (base,four_scores,eight_scores)]
    res["both_wrong_now_fixed"] = int((~base_good & ~prev_good & good).sum())
    res["both_right_now_harmed"] = int((base_good & prev_good & ~good).sum())
    return res


def freeze(ids,parent,ordinary,local,score,evidence):
    name = "proposal_"+VERSION
    dest,signed = four.ART/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet = dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,parent=parent,ordinary=ordinary,local=local,weight=.5,clip=CLIP)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored = replay(z["parent"],z["ordinary"],z["local"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(score,restored)
    csv = dest/"submission.csv"
    df = pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5))
    df.to_csv(csv,index=False)
    prob = dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(prob,index=False)
    read = pd.read_csv(prob,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(read.probability,score)
    np.testing.assert_array_equal(read.reload_probability,score)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported,score>=.5)
    checks = validate_submission(csv,ROOT/"data/official/test.csv")
    manifest = dict(**checks,version=VERSION,training_rows=8693,changed=evidence["test"]["vs_59260190"],
                    parent_submission_ref="59260190",model_sha256=sha256(packet),reload_difference=0)
    for folder in (dest,signed):
        for key,doc in (("manifest",manifest),("selection",dict(version=VERSION,**evidence))):
            (folder/f"{key}.json").write_text(json.dumps(doc,indent=2)+"\n")


def main():
    assert inspect.signature(four.TabICLClassifier).parameters["n_estimators"].default==8
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    x,y,groups,ids = four.load_manifest()
    rid,truth,parent,known,late = load_four_member()
    np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,truth)
    assert sha256(four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    four.torch.set_num_threads(2)
    four.torch.set_num_interop_threads(1)
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    n=len(y)
    with np.load(four.ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold=z["folds"][0,:n]
    packet, csv = verified_packet("proposal_rank_first_four_view_tabicl","prediction_packet.npz","59295372","0.83376")
    np.testing.assert_array_equal(ids[n:],csv.PassengerId)
    previous = np.full(n,np.nan)
    new = np.full(n,np.nan)
    evidence = dict(reference="59260190",additional_reference="59295372",four_member_packet_sha256=sha256(packet),
                    members=8,half_log_odds_weight=.5,clip=CLIP,support_size=2048,folds={},
                    design="Change only the native TabICL member count from four to its official default eight. "
                           "Frozen support IDs, query routing, seed 441, ordinary and six local models match.")
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        rows = np.arange(n,len(ids)) if tag=="full" else np.flatnonzero(known & (fold==int(tag[-1])))
        views = forecast(tag,rows,x,y,groups,ids,parent)
        if tag!="full":
            previous[rows],new[rows] = views[4][2],views[8][2]
            mask = np.isin(np.arange(n),rows)
            evidence["folds"][tag] = paired(y,parent[:n],previous,new,mask)
            covered=np.isfinite(new)
            evidence["evaluated"] = paired(y,parent[:n],previous,new,covered)
            evidence["later"] = paired(y,parent[:n],previous,new,late)
            print(tag,json.dumps(evidence["folds"][tag]),flush=True)
            if tag=="fold3":
                np.testing.assert_array_equal(covered,known)
        else:
            with np.load(packet) as z:
                for key,a in (("ordinary",views[4][0]),("local",views[4][1]),("parent",parent[n:])):
                    np.testing.assert_array_equal(z[key],a)
            np.testing.assert_array_equal(csv.Transported,views[4][2]>=.5)
            p=views[8][2]
            base=parent[n:]>=.5
            four_decision=views[4][2]>=.5
            changes=base!=(p>=.5)
            buf=pd.DataFrame(dict(PassengerId=ids[n:],Transported=p>=.5)).to_csv(index=False).encode()
            import hashlib
            digest=hashlib.sha256(buf).hexdigest()
            receipts=[json.loads(f.read_text()) for f in (ROOT/"reports").glob("*/online_attempts/*.json")]
            duplicates=[r["submission_ref"] for r in receipts if r.get("file_sha256")==digest and r.get("submission_ref")]
            evidence["test"]=dict(rows=len(p),vs_59260190=int(changes.sum()),
                                  vs_59295372=int(np.sum((p>=.5)!=four_decision)),
                                  both_agreed_now_changed=int(np.sum(changes & (base==four_decision))),
                                  false_to_true=int(np.sum(changes & ~base)),true_to_false=int(np.sum(changes & base)),
                                  duplicate_refs=duplicates)
            if not duplicates:
                freeze(ids[n:],parent[n:],views[8][0],views[8][1],p,evidence)
            print("test",evidence["test"],flush=True)
        (REPORT/"results.json").write_text(json.dumps(evidence,indent=2)+"\n")
        if tag=="fold0":
            both=evidence["evaluated"]
            if all(both[k]["harmed"]-both[k]["fixed"]>=8 for k in ("vs_59260190","vs_59295372")):
                break
        if tag=="fold3":
            if all(v["fixed"]<v["harmed"] for k,v in evidence["evaluated"].items() if k.startswith("vs_")):
                break


if __name__=="__main__":
    with threadpool_limits(2):
        main()
