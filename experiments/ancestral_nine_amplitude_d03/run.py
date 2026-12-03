"""Trace confidence one generation before the nine-vote release was cast to a bool."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import peer_bill_correction as peer
from experiments.causilo_full_control_d03.run import comparison
from export_selected_dissent_n24 import NAME as NINE,nine_votes,feature_bank,ensemble_probability
from full_roster_booking_validation_n23 import data,FAMILIES
from full_roster_adaptive_bill_prior_n23 import EVIDENCE
from relational_error_corrector import logit as peer_logit
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member

OUT=ART/"ancestral_nine_amplitude_d03"
REPORT=ROOT/"reports/ancestral_nine_amplitude_d03"


def official(name,ids):
    directory=ART/name
    digest=sha256(directory/"submission.csv")
    manifest=json.loads((directory/"manifest.json").read_text())
    assert digest==manifest["sha256"]
    receipt,=(ROOT/"reports"/name/"online_attempts").glob("*.json")
    assert json.loads(receipt.read_text())["file_sha256"]==digest
    a=pd.read_csv(directory/"test_probabilities.csv",converters={"probability":float})
    np.testing.assert_array_equal(a.PassengerId,ids)
    np.testing.assert_array_equal(a.probability>=.5,pd.read_csv(directory/"submission.csv").Transported)
    return a.probability.to_numpy()


def join_votes(ids,y,fold):
    scores=[]
    for name in [*FAMILIES,"mitra96"]:
        with np.load(ART/f"nov23_full_roster_booking_validation/{name}.npz") as z:
            np.testing.assert_array_equal(z["passenger"],ids)
            np.testing.assert_array_equal(z["y"],y)
            np.testing.assert_array_equal(z["fold"],fold)
            scores.append(z["p"])
    with np.load(ART/"nov23_bill_prior_balance/full.npz") as z:
        np.testing.assert_array_equal(z["passenger"],ids);np.testing.assert_array_equal(z["fold"],fold)
        np.testing.assert_array_equal(z["y"],y)
        scores.extend(z[name] for name in EVIDENCE)
    return np.column_stack(scores)


def recover(ids,y,known):
    raw,labels,g,fold=data()
    n=len(y)
    np.testing.assert_array_equal(raw.PassengerId,ids[:n])
    np.testing.assert_array_equal(labels,y)
    with np.load(ART/"nov26_patched_cabins/known_0_1_2_3_4_5_6_7.npz") as z:
        np.testing.assert_array_equal(z["fold"],fold)
        v131=z["prior"]
        np.testing.assert_array_equal(known,v131>=0)
    names,peer_use,_,features=peer.context()
    np.testing.assert_array_equal(names,ids)
    oof_tree=np.full(n,np.nan);v108=oof_tree.copy()
    components=join_votes(ids[:n],y,fold)
    for k in range(8):
        t,q=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        assert not np.intersect1d(g[t],g[q]).size
        with np.load(ART/f"nov24_permutation_selection/full_{k}.npz") as selected, np.load(
                ART/f"nov26_patched_cabins/fold{k}.npz") as repaired, np.load(
                ART/f"nov25_grouped_peer_teacher/release{k}.npz") as shifted, np.load(
                ART/f"nov25_grouped_peer_teacher/outer{k}.npz") as teacher:
            for packet,train,query,truth in [(selected,"train","query","labels"),(repaired,"t","q","train_y"),(teacher,"t","q","labels")]:
                np.testing.assert_array_equal(packet[train],t);np.testing.assert_array_equal(packet[query],q)
                np.testing.assert_array_equal(packet[truth],y[t])
            np.testing.assert_array_equal(shifted["q"],q)
            np.testing.assert_array_equal(shifted["ids"],ids[q])
            oof_tree[q]=selected["prob"][:,1]
            repaired_base=repaired["native"].copy()
            repaired_base[np.searchsorted(q,repaired["patch_ids"])]=repaired["patch_p"]
            before=repaired_base.astype(np.float32).astype(str).astype(float)
            active=peer_use[q]
            before[active]=expit(peer_logit(before[active])+shifted["shift"][active])
            saved=shifted["p108"]
            np.testing.assert_array_equal(before[np.isfinite(saved)],saved[np.isfinite(saved)])
            v108[q]=before
    unanimous=((components>=.5)==v131[:,None]).all(1) & known
    local_nine=np.where(unanimous,oof_tree,v131)
    test=pd.read_csv(ROOT/"data/raw/test.csv",usecols=lambda col:col!="Name")
    testids=ids[n:]
    np.testing.assert_array_equal(testids,test.PassengerId)
    test131=official("proposal_v131_party_consensus",testids)
    assert np.isin(test131,[0,1]).all()
    test108=official("proposal_v108_party_bills",testids)
    test106=official("proposal_nov18_peer_cabin",testids).copy()
    active=peer_use[n:]
    test106[active]=expit(peer_logit(test106[active])+peer.apply(joblib.load(
        ART/"proposal_v108_party_bills/peer_coefficients.joblib"),features[n:][active]))
    np.testing.assert_allclose(test106,test108,atol=1e-14,rtol=0)
    test96=official("proposal_online_first_counts15",testids)
    raw_votes=nine_votes(raw,test,y,g,test96)
    test_gate=((raw_votes>=.5)==(test131>=.5)[:,None]).all(1)
    tree_path=ART/NINE/"ensemble.joblib"
    assert sha256(tree_path)==json.loads((ART/NINE/"manifest.json").read_text())["model_sha256"]
    bundle=joblib.load(tree_path)
    values,columns,_=feature_bank(test)
    design=pd.DataFrame(values,columns=columns).reindex(columns=bundle["fields"],fill_value=0)
    tree=ensemble_probability(bundle["models"],design.to_numpy())
    test_nine=official(NINE,testids)
    np.testing.assert_allclose(np.where(test_gate,tree,test131),test_nine,atol=1e-14,rtol=0)
    return np.r_[local_nine,test_nine],np.r_[v108,test108],np.r_[unanimous,test_gate]


def revise(parent,old,scale):
    result=parent.copy()
    changed=scale!=1
    delta=np.where(old[changed],1,-1)*np.log(2)*(scale[changed]-1)
    result[changed]=expit(logit(np.clip(parent[changed],1e-15,1-1e-15))+delta)
    return result


def freeze(ids,parent,old,nine,active,expected,report):
    version="rank_first_recovered_nine_amplitude"
    name="proposal_"+version
    folder,signed=ART/name,ROOT/"reports"/name
    folder.mkdir(exist_ok=True);signed.mkdir(exist_ok=True)
    packet=folder/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,champion=parent,old_vote=old,nine=nine,active=active)
    with np.load(packet) as z:
        for k,v in (("ids",ids),("champion",parent),("old_vote",old),("nine",nine),("active",active)):
            np.testing.assert_array_equal(z[k],v)
        loaded=revise(z["champion"],z["old_vote"],np.where(z["active"],np.abs(2*z["nine"]-1),1))
    np.testing.assert_array_equal(loaded,expected)
    restored=folder/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=expected,reload_probability=loaded)).to_csv(restored,index=False)
    read=pd.read_csv(restored,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(read.PassengerId,ids);np.testing.assert_array_equal(read.probability,expected)
    np.testing.assert_array_equal(read.reload_probability,loaded)
    decisions=folder/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=expected>=.5)).to_csv(decisions,index=False)
    verified=validate_submission(decisions,ROOT/"data/official/test.csv")
    duplicates=[str(p.relative_to(ROOT)) for p in (ROOT/"reports").glob("*/online_attempts/*.json")
                if json.loads(p.read_text()).get("file_sha256")==verified["sha256"]]
    unique=[p.parent.name for p in ART.glob("proposal_*/submission.csv") if p.parent!=folder and sha256(p)==verified["sha256"]]
    manifest=dict(**verified,version=version,training_rows=8693,model_sha256=sha256(packet),reload_difference=0,
                  changed=int(((expected>=.5)!=(parent>=.5)).sum()),parent_submission_ref="59260190")
    selection=dict(version=version,method="Scale the old 2:1 vote by the confidence of the verified nine-vote tree "
                   "only where its probability was recovered. Keep binary fallback votes at their deployed strength.",
                   validation=report["methods"]["recovered_tree"],
                   coverage=report["coverage"],scored_duplicates=duplicates,other_identical_exports=unique,
                   to_true=int(((expected>=.5)&(parent<.5)).sum()),to_false=int(((expected<.5)&(parent>=.5)).sum()),
                   script_sha256=sha256(Path(__file__)),historical_source_sha256=sha256(OUT/"sources.npz"))
    for directory in (folder,signed):
        for key,val in [("manifest",manifest),("selection",selection)]:
            (directory/f"{key}.json").write_text(json.dumps(val,indent=2)+"\n")
    return name


def run():
    ids,y,parent,known,later=load_four_member()
    n=len(y)
    with np.load(ART/"dec02_recovered_incumbent_amplitude/paired.npz") as z, np.load(
            ART/"dec02_audit_exact_profile_donors/aligned.npz") as ancestor:
        np.testing.assert_array_equal(z["ids"],ids);np.testing.assert_array_equal(ancestor["ids"],ids)
        origin,mirrored,old=z["origin"],z["mirrored_after_foundation"],ancestor["parent"]
    nine,earlier,gate=recover(ids,y,known)
    use=origin==0
    np.testing.assert_array_equal((nine[use]>=.5)^mirrored[use],old[use])
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids);fold=z["folds"][0,:n]
    # Only give up old-vote strength on the previously opaque hard-nine rows, preserving later recovery.
    weights=np.ones(len(ids))
    weights[use]=np.abs(2*nine[use]-1)
    proxy=weights.copy()
    proxy[use & ~gate]=np.abs(2*earlier[use & ~gate]-1)
    report=dict(reference=59260190,certified_rows=int(known.sum()),actual_test_rows=len(ids)-n,
                note="Official nine-vote confidence is the selected-tree probability when all nine votes agree, otherwise v131 exported exactly 0 or 1. The grouped historical replay uses the original eightfold recipe with the same fields and verified held orders. V108 probabilities precede the hard v131 gate; their magnitude on v131 fallback rows is a proxy only. Existing later layers are left alone.",
                policy="On previously hard-nine rows scale old odds from 2:1 to 2**abs(2*p-1): add signed log(2)*(scale-1) to current odds; use either recovered nine-vote amplitude alone or V108 as a fallback; coefficients fixed before scoring.",
                coverage={},methods={})
    for tag,take in [("known",np.r_[known,np.zeros(len(ids)-n,bool)]),("later",np.r_[later,np.zeros(len(ids)-n,bool)]),
                     ("test",np.arange(len(ids))>=n)]:
        report["coverage"][tag]=dict(rows=int(take.sum()),previous_hard_nine=int((use&take).sum()),
            recovered_soft_nine=int((use&gate&take).sum()),still_binary_v131=int((use&~gate&take).sum()),
            other_later_layers=int((~use&take).sum()))
    for label,scale in [("recovered_tree",weights),("with_v108_proxy",proxy)]:
        p=revise(parent,old,scale)
        def stats(m):
            i=np.flatnonzero(m)
            return comparison(y[i],parent[i],p[i])
        report["methods"][label]=dict(all=stats(known),later=stats(later),folds=[stats(known&(fold==k)) for k in range(5)],
                                     test_changed=int(((p[n:]>=.5)!=(parent[n:]>=.5)).sum()))
    REPORT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/"sources.npz",ids=ids,known=known,nine=nine,v108=earlier,gate=gate,hard_nine=use,old=old)
    result=report["methods"]["recovered_tree"]
    if result["all"]["net"]>0 and result["later"]["net"]>0 and result["test_changed"]:
        report["frozen"]=freeze(ids[n:],parent[n:],old[n:],nine[n:],use[n:]&gate[n:],
                                revise(parent[n:],old[n:],weights[n:]),report)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["coverage"],flush=True)
    print({k:(v["all"],v["later"],v["test_changed"]) for k,v in report["methods"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
