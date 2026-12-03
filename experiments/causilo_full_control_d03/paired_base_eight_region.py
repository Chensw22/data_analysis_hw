"""Cross the paired-target global ensemble with the independent eight-member regional fit."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison, load_validation
from experiments.causilo_seed_base_d03.run import score
from scored_context_incumbent import ART, load_four_member

VERSION = "rank_first_paired_global_eight_region"
REPORT = ROOT / "reports" / "causilo_paired_target_views_d03" / "joint_region.json"


def component_scores(ids, y, parent, known):
    n = len(y)
    ordinary, full, local, fold = load_validation(ids,y,known)
    with np.load(ART/"dec02_audit_exact_profile_donors/aligned.npz") as previous:
        np.testing.assert_array_equal(previous["ids"],ids)
        old_vote = previous["parent"][:n]
    with np.load(ART/"causilo_cluster_context_d02/aligned.npz") as one:
        np.testing.assert_array_equal(one["ids"],ids[:n])
        one_cluster, one_ordinary = one["conditioned"], one["original"]
    eight, mirrored = np.full(n,np.nan), np.full(n,np.nan)
    for k in range(5):
        query = np.flatnonzero(known & (fold==k))
        with np.load(ART/"causilo_paired_target_views_d03"/f"{k}.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids[query])
            mirrored[query]=z["p"]
        for c in range(6):
            file=f"fold{k}_cluster{c}.npz"
            with np.load(ART/"causilo_eight_context_members_d03"/file) as z, np.load(
                    ART/"causilo_four_member_context_d02"/file) as four:
                q=z["q"]
                np.testing.assert_array_equal(z["ids"],ids[q])
                np.testing.assert_array_equal(q,four["query"])
                np.testing.assert_array_equal(local[q],four["p"])
                assert np.isin(q,query).all() and np.isnan(eight[q]).all()
                eight[q]=z["p"]
    np.testing.assert_array_equal(np.isfinite(eight),known)
    np.testing.assert_array_equal(np.isfinite(mirrored),known)
    before = score(full,old_vote,one_cluster,one_ordinary,local,ordinary)
    np.testing.assert_array_equal(before[known],parent[:n][known])
    paired = (full.astype(float)+mirrored)/2
    base_only = score(paired,old_vote,one_cluster,one_ordinary,local,ordinary)
    region_only = score(full,old_vote,one_cluster,one_ordinary,eight,ordinary)
    joint = score(paired,old_vote,one_cluster,one_ordinary,eight,ordinary)
    return base_only, region_only, joint, fold


def validation(ids, y, parent, known, later):
    n=len(y)
    base_only,region_only,joint,fold=component_scores(ids,y,parent,known)
    masks=dict(all=known,later=later,**{f"fold{k}":known & (fold==k) for k in range(5)})
    return {key:{scope:comparison(y[m],reference[m],joint[m]) for scope,m in masks.items()}
            for key,reference in (("parent",parent[:n]),("paired_only",base_only),("eight_region_only",region_only))}


def main():
    ids,y,parent,known,later=load_four_member()
    result=validation(ids,y,parent,known,later)
    evidence=dict(version=VERSION,reference=59260190,results=result,
        method="Combine the original and reverse-target four-member global fits and keep all eight regional members. Retain the four-member ordinary denominator. Both components were independently frozen as research directions before either obtained a competition score.")
    keep=all(result[name]["all"]["net"]>0 and result[name]["later"]["net"]>=0
             for name in ("parent","paired_only","eight_region_only"))
    evidence["eligible"]=keep
    REPORT.write_text(json.dumps(evidence,indent=2)+"\n")
    print(keep,{k:(v["all"]["net"],v["later"]["net"]) for k,v in result.items()})


if __name__=="__main__":
    main()
