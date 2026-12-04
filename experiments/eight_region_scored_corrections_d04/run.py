"""Apply two previously scored, fixed corrections separately to the eight-member regional forecast."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_full_control_d03.validation_mix import cohort
from experiments.tabicl_cluster_context_d02.conditional_calibration import basis, fit, overlap_basis
from experiments.tabicl_cluster_context_d02.conditional_committee import inputs
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_eight_region, load_four_member, verified_packet

STUDY = "eight_region_scored_corrections_d04"
SOURCES = {"nine": ("rank_first_recovered_nine_amplitude", "59293243"),
           "spline": ("rank_first_tabicl_conditional_calibration", "59298458")}
CLIP = {"nine": 1e-15, "spline": 1e-7}
REPORTS = ROOT / "reports"


def revise(parent, delta, clip):
    out = parent.copy()
    active = delta != 0
    out[active] = expit(logit(np.clip(parent[active], clip, 1 - clip)) + delta[active])
    return out


def nine_increment(ids, known, frozen, n):
    source = ART / "ancestral_nine_amplitude_d03/sources.npz"
    selection = REPORTS / ("proposal_" + SOURCES["nine"][0]) / "selection.json"
    assert sha256(source) == json.loads(selection.read_text())["historical_source_sha256"]
    with np.load(source) as s, np.load(frozen) as official:
        np.testing.assert_array_equal(ids, s["ids"])
        np.testing.assert_array_equal(known, s["known"])
        active = s["gate"] & s["hard_nine"]
        for key, values in (("ids", ids), ("active", active), ("nine", s["nine"]), ("old_vote", s["old"])):
            np.testing.assert_array_equal(official[key], values[n:])
        out = np.zeros(len(ids))
        out[active] = np.where(s["old"][active], 1., -1.) * np.log(2.) * (np.abs(2*s["nine"][active]-1)-1.)
    return out


def spline_increment(ids, y, baseline, known, later, folds, groups, frozen):
    n = len(y)
    logits, _ = inputs(ids, n, baseline, known)
    anchor = logits[:, 0]
    disagreement = logits[:, 2] - anchor
    delta = np.full(len(ids), np.nan)
    for k in range(5):
        t = np.flatnonzero(known & ~later & (folds != k))
        q = np.flatnonzero(known & (folds == k))
        if k == 4:
            np.testing.assert_array_equal(q, np.flatnonzero(later))
            q = np.r_[q, np.arange(n,len(ids))]
        assert not np.intersect1d(groups[t], groups[q]).size
        a, qa = basis(anchor[t], anchor[q])
        b, qb = basis(disagreement[t], disagreement[q])
        joint = np.column_stack([a, overlap_basis(a,b-b.mean(axis=0))])
        qjoint = np.column_stack([qa, overlap_basis(qa,qb-b.mean(axis=0))])
        marginal, conditional = fit(anchor[t], a, y[t]), fit(anchor[t], joint, y[t])
        delta[q] = qjoint @ conditional - qa @ marginal
    with np.load(frozen) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["base"], anchor[n:])
        signed = z["joint_basis"] @ z["conditional"] - z["anchor_basis"] @ z["marginal"]
        np.testing.assert_allclose(delta[n:], signed, rtol=0, atol=1e-7)
        delta[n:] = signed
    return delta


def archive(ids, parent, delta, candidate, key, selection):
    version = "rank_first_eight_region_" + key
    dest, signed = [d / ("proposal_" + version) for d in (ART, REPORTS)]
    for folder in (dest, signed):
        folder.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=parent, delta=delta, clip=CLIP[key])
    with np.load(packet) as z:
        for name, value in (("ids", ids), ("parent", parent), ("delta", delta), ("clip", CLIP[key])):
            np.testing.assert_array_equal(z[name], value)
        replay = revise(z["parent"], z["delta"], z["clip"].item())
    np.testing.assert_array_equal(replay, candidate)
    table = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=replay>=.5)).to_csv(table,index=False)
    frame = dest / "test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=candidate,reload_probability=replay)).to_csv(frame,index=False)
    read = pd.read_csv(frame,converters={"probability":float,"reload_probability":float})
    for values in (read.probability,read.reload_probability):
        np.testing.assert_array_equal(values,candidate)
    checked = validate_submission(table,ROOT/"data/official/test.csv")
    assert checked["sha256"] == selection["csv_sha256"]
    manifest = dict(**checked,version=version,training_rows=8693,parent_submission_ref="59325896",
                    model_sha256=sha256(packet),reload_difference=0,changed=selection["test_changes"])
    for folder in (dest,signed):
        for name,data in (("manifest",manifest),("selection",dict(selection,version=version))):
            (folder/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")


def main():
    ids, y, champion, known, later = load_eight_region()
    other_ids, other_y, prior, other_known, other_later = load_four_member()
    for a,b in zip((ids,y,known,later),(other_ids,other_y,other_known,other_later)):
        np.testing.assert_array_equal(a,b)
    n = len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        folds, groups, cells = z["folds"][0,:n], z["group"], z["cells"]
    scopes = {"all":known,"later":later,**{f"fold{k}":known & (folds==k) for k in range(5)}}
    report = dict(reference="59325896", previous_reference="59260190",
                  gate="Freeze each pre-specified correction with positive pooled accuracy and distinct test CSV.",
                  note="Both historical corrections use their original inputs and coefficients. Each trial changes only the odds to which that correction is added. The two corrections are evaluated separately.",
                  models={})
    oof_moves, test_moves, gains = {}, {}, {}
    outputs = dict(ids=ids, y=y, known=known, fold=folds, champion=champion)
    for key,(name,ref) in SOURCES.items():
        source = "proposal_"+name
        packet, csv = verified_packet(source,"prediction_packet.npz",ref,"0.83376")
        if key=="nine":
            delta = nine_increment(ids,known,packet,n)
        else:
            delta = spline_increment(ids,y,prior,known,later,folds,groups,packet)
        old = revise(prior,delta,CLIP[key])
        np.testing.assert_array_equal(ids[n:], csv.PassengerId)
        np.testing.assert_array_equal(old[n:]>=.5,csv.Transported)
        original = pd.read_csv(ART/source/"test_probabilities.csv",converters={"probability":float})
        np.testing.assert_array_equal(original.PassengerId,ids[n:])
        np.testing.assert_allclose(original.probability,old[n:],atol=1e-14,rtol=0)
        s = json.loads((REPORTS/source/"selection.json").read_text())
        history = s["validation"] if key=="nine" else s["results"]["increment"]
        for scope, mask in scopes.items():
            past = history["folds"][int(scope[-1])] if key=="nine" and scope.startswith("fold") else history[scope]
            now = comparison(y[mask],prior[:n][mask],old[:n][mask])
            for stat in ("rows","net","fixed","harmed"):
                assert now[stat]==past[stat]
        candidate = revise(champion,delta,CLIP[key])
        num = candidate>=.5
        disputed = num!=(champion>=.5)
        scores = {scope:comparison(y[m],champion[:n][m],candidate[:n][m]) for scope,m in scopes.items()}
        csv_bytes = pd.DataFrame(dict(PassengerId=ids[n:],Transported=num[n:])).to_csv(index=False).encode()
        digest = hashlib.sha256(csv_bytes).hexdigest()
        receipts = [r.get("submission_ref") for p in REPORTS.glob("*/online_attempts/*.json")
                    if (r:=json.loads(p.read_text())).get("file_sha256")==digest]
        this_name = "proposal_rank_first_eight_region_"+key
        others = [p.parent.name for p in ART.glob("proposal_*/submission.csv")
                  if p.parent.name!=this_name and sha256(p)==digest]
        prior_move = (old>=.5)!=(prior>=.5)
        entry = dict(method=key, source_ref=ref,parent_ref="59325896",
                     source_packet_sha256=sha256(packet),fixed_formula_replayed_on_original=True,
                     scores=scores, test_changes=int(disputed[n:].sum()),csv_sha256=digest,
                     original_changes_common_test=int((prior_move[n:] & disputed[n:]).sum()),
                     original_changes_common_oof=int((prior_move[:n] & disputed[:n] & known).sum()),
                     submitted_identical=receipts,other_identical=others)
        entry["eligible"] = bool(scores["all"]["net"]>0 and entry["test_changes"] and not receipts and not others)
        report["models"][key]=entry
        test_moves[key]=disputed[n:]
        oof_moves[key]=disputed[:n] & known
        gains[key]=(num[:n][known]==y[known]).astype(int)-((champion[:n][known]>=.5)==y[known]).astype(int)
        outputs[key]=candidate
        outputs[key+"_delta"]=delta
        if entry["eligible"]:
            archive(ids[n:],champion[n:],delta[n:],candidate[n:],key,entry)
    overlap=oof_moves["nine"] & oof_moves["spline"]
    report["shared_changes"]=dict(oof=int(overlap.sum()),test=int((test_moves["nine"] & test_moves["spline"]).sum()),
                                  correctly_changed=int(((outputs["nine"][:n]>=.5)[overlap]==y[overlap]).sum()))
    report["test_mix_paired_booking_bootstrap"]=cohort(groups[:n][known],cells[:n][known],gains,
                                                       np.bincount(cells[n:],minlength=8)/len(ids[n:]))
    directory,docs = ART/STUDY,REPORTS/STUDY
    for folder in (directory,docs):
        folder.mkdir(exist_ok=True)
    np.savez_compressed(directory/"aligned.npz",**outputs)
    (docs/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print([(k,v["scores"]["all"]["net"],v["scores"]["later"]["net"],v["test_changes"],v["eligible"]) for k,v in report["models"].items()])


if __name__=="__main__":
    with threadpool_limits(1):
        main()
