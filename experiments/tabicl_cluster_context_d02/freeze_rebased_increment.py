"""Replay the existing TabICL retrieval increment on the scored four-member Causilo release."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_four_member

ART = ROOT / "artifacts"
REPORT = ROOT / "reports"
SOURCE = ART / "tabicl_cluster_context_d02"
PREVIOUS = "proposal_rank_first_four_member_cluster_exploratory"
CONSENSUS = "proposal_rank_first_cluster_consensus"
VERSION = "rank_first_rebased_tabicl_increment"
NAME = "proposal_" + VERSION
HISTORY_CUTOFF = "2026-12-03T08:46:56.748129+00:00"


def replay(parent, ordinary, expert, weight, clip):
    p, a, b = (logit(np.clip(v, clip, 1-clip)) for v in (parent, ordinary, expert))
    return expit(p + weight * (b-a))


def metrics(y, parent, result, m):
    a, b = (parent[m] >= .5) == y[m], (result[m] >= .5) == y[m]
    return dict(rows=int(m.sum()), correct_before=int(a.sum()), correct_after=int(b.sum()),
                fixed=int((~a & b).sum()), harmed=int((a & ~b).sum()))


def verify_arm(path, ids, y, group, allowed):
    with np.load(path) as z:
        s, q = z["support"], z["ask"]
        np.testing.assert_array_equal(z["support_ids"],ids[s])
        np.testing.assert_array_equal(z["support_labels"],y[s])
        np.testing.assert_array_equal(z["query_ids"],ids[q])
        assert len(np.unique(s)) == 2048 and np.isin(s,allowed).all()
        assert not np.isin(group[s],group[q]).any()
        return q, z["p"], s


def original_scores(tag, ids, y, group, train, rows):
    native_rows, ordinary, support = verify_arm(SOURCE/f"{tag}_ordinary.npz", ids, y, group, train)
    np.testing.assert_array_equal(native_rows, rows)
    expert = np.full(len(rows), np.nan)
    all_supports = []
    for i in range(6):
        q, p, selected = verify_arm(SOURCE/f"{tag}_cluster{i}.npz", ids, y, group, train)
        ix = np.searchsorted(rows,q)
        np.testing.assert_array_equal(rows[ix],q)
        assert np.isnan(expert[ix]).all()
        expert[ix] = p
        all_supports.append(selected)
    assert np.isfinite(expert).all()
    return ordinary,expert,support,all_supports


def main():
    ids,y,parent,known,later = load_four_member()
    n = len(y)
    group = np.array([i[:4] for i in ids])
    assert (n, len(ids)-n) == (8693,4277)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        folds,reserved = z["folds"][0,:n],z["reserved"][:n]
    score = np.full(n,np.nan)
    weight,clip = .5,1e-7
    with np.load(SOURCE/"aligned.npz") as archived:
        np.testing.assert_array_equal(archived["ids"],ids[:n])
        np.testing.assert_array_equal(archived["y"],y)
        np.testing.assert_array_equal(archived["evaluated"],known)
        for k in range(5):
            train = np.flatnonzero((folds!=k)&~reserved)
            rows = np.flatnonzero((folds==k)&known)
            a,b,_,_ = original_scores(f"fold{k}",ids,y,group,train,rows)
            np.testing.assert_array_equal(archived["scores"][rows],np.column_stack((a,b)))
            score[rows] = replay(parent[rows],a,b,weight,clip)
    region = {"overall":known,"early":known & ~later,"later":later}
    region.update({f"fold{k}":known & (folds==k) for k in range(5)})
    validation = {name:metrics(y,parent[:n],score,m) for name,m in region.items()}
    train,rows = np.arange(n),np.arange(n,len(ids))
    a,b,support,clusters = original_scores("full",ids,y,group,train,rows)
    packet0 = ART/CONSENSUS/"prediction_packet.npz"
    assert sha256(packet0) == json.loads((REPORT/CONSENSUS/"manifest.json").read_text())["model_sha256"]
    with np.load(packet0) as original:
        for key,values in (("ids",ids[n:]),("train_ids",ids[:n]),("tabicl_native",a),("tabicl_local",b),
                           ("ordinary_support",support),("cluster_supports",clusters)):
            np.testing.assert_array_equal(original[key],values)
    result = replay(parent[n:],a,b,weight,clip)
    out = pd.DataFrame({"PassengerId":ids[n:],"Transported":result>=.5})
    history = []
    for p in sorted(REPORT.glob("*/online_attempts/*.json")):
        attempt = json.loads(p.read_text())
        if (attempt.get("evaluation",{}).get("Status") != "COMPLETE"
                or attempt.get("started_at_utc","") > HISTORY_CUTOFF):
            continue
        csv = ART/p.parents[1].name/"submission.csv"
        if csv.exists() and sha256(csv) == attempt.get("file_sha256"):
            prior = pd.read_csv(csv)
            np.testing.assert_array_equal(prior.PassengerId,out.PassengerId)
            history.append(dict(ref=attempt["submission_ref"], changes=int((prior.Transported != out.Transported).sum())))
    assert any(str(h["ref"])=="59260190" for h in history)
    assert min(h["changes"] for h in history)>0
    target, report = ART/NAME, REPORT/NAME
    for folder in (target,report):
        folder.mkdir(exist_ok=True)
    packet = target/"prediction_packet.npz"
    if not packet.is_file():
        np.savez_compressed(packet, ids=ids[n:],parent=parent[n:],ordinary=a,expert=b,weight=weight,clip=clip)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        restored = replay(z["parent"],z["ordinary"],z["expert"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(restored,result)
    csv = target/"submission.csv"
    out.to_csv(csv,index=False)
    probability = target/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],probability=result,reload_probability=restored)).to_csv(probability,index=False)
    saved = pd.read_csv(probability,float_precision="round_trip")
    np.testing.assert_array_equal(saved.probability,result)
    np.testing.assert_array_equal(saved.reload_probability,restored)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported,result>=.5)
    changes = (result>=.5)!=(parent[n:]>=.5)
    checked = validate_submission(csv,ROOT/"data/official/test.csv")
    all_receipts = [json.loads(p.read_text()) for p in REPORT.glob("*/online_attempts/*.json")]
    assert not any(r.get("file_sha256")==checked["sha256"] and r.get("run")!=NAME for r in all_receipts)
    manifest = dict(**checked,version=VERSION,training_rows=n,parent_submission_ref="59260190",changed=int(changes.sum()),
                    model_sha256=sha256(packet),reload_difference=0)
    selection = dict(version=VERSION,reference="59260190",weight=weight,clip=clip,
                     method="Use the full pre-existing TabICLv2 retrieved-minus-ordinary log-odds increment "
                            "at its original half weight on the scored four-member Causilo predictor.",
                     previous_evaluation="The original TabICL study compared the same increment against 59258194. "
                                         "The separate direction-consensus submission 59259682 scored 0.83235.",
                     limitation="Exploratory choice after comparing existing candidates; these validation bookings "
                                "have been used previously. Each TabICL context samples 2048 from its training pool.",
                     original_test_fit=dict(training_pool=n,test_rows=len(result),models=7,support_per_model=2048),
                     validation=validation,false_to_true=int((changes & (result>=.5)).sum()),
                     true_to_false=int((changes & (result<.5)).sum()), historical_csvs_checked=len(history),
                     history_cutoff_utc=HISTORY_CUTOFF,
                     closest_prior=sorted(history,key=lambda h:h["changes"])[:4],
                     source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                                    [SOURCE/"aligned.npz",packet0,ART/PREVIOUS/"prediction_packet.npz",
                                     REPORT/"tabicl_cluster_context_d02/results.json",Path(__file__)]})
    for dest in (target,report):
        for name,data in (("manifest.json",manifest),("selection.json",selection)):
            (dest/name).write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(dict(manifest=manifest,validation=validation,near=selection["closest_prior"])))


if __name__=="__main__":
    main()
