"""Measure actual additional error coverage on the previously unreached 448 held passengers."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.error_coverage_d04.independent_families import additional_forecasts
from experiments.error_coverage_d04.run import panels
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL,STUDY,region_scores
from scored_context_incumbent import ART,load_crossed_region,load_label_sensitive,representation_contexts


def coverage():
    ids,y,old,known,later=load_crossed_region()
    roster,truth,best,mask,_=load_label_sensitive()
    for a,b in ((ids,roster),(y,truth),(known,mask)):
        np.testing.assert_array_equal(a,b)
    n=len(y)
    frame,original,added=panels(ids,y,old,known)
    votes=np.column_stack([original,*[p>=.5 for p in added.values()]])
    old_vote=votes[:,0]
    unanimous=(votes==old_vote[:,None]).all(1)
    earlier=additional_forecasts(ids,y,known)
    for p in earlier.values():
        unanimous &= ~np.isfinite(p[known]) | ((p[known]>=.5)==old_vote)
    wrong=old_vote!=y[known]
    assert np.sum(unanimous&wrong)==448
    new={"scored_59334900":best[:n]}
    def put(name,q,p):
        assert np.isfinite(p).all() and np.all(known[q])
        v=new.setdefault(name,np.full(n,np.nan))
        assert np.isnan(v[q]).all()
        v[q]=p
    for k,(q,_,_) in enumerate(representation_contexts(ids,n,known)):
        if k==5:
            break
        tag=f"fold{k}"
        put("tabicl_sensitive_native",q,region_scores(CONTROL,tag,0,ids,y,q))
        put("tabicl_invariant_native",q,region_scores(STUDY,tag,0,ids,y,q))
        for arm in ("leaf","tree"):
            with np.load(ART/"grande_leaf_weight_d04"/f"{tag}_{arm}.npz") as z:
                np.testing.assert_array_equal(z["ids"],ids[q])
                np.testing.assert_array_equal(z["q"],q)
                put("grande_"+arm,q,z["p"])
        for suffix in ("","_reversed"):
            with np.load(ART/"booking_conformity_ranks_d04"/f"{tag}{suffix}.npz") as z:
                np.testing.assert_array_equal(z["ids"],ids[q])
                for arm in ("real","control"):
                    put("conformity_"+arm+suffix,q,z[arm])
    for v in new.values():
        np.testing.assert_array_equal(np.isfinite(v),known)
    dissent={name:(v[known]>=.5)!=old_vote for name,v in new.items()}
    def measures(s):
        m=s&unanimous
        return dict(correct=int(np.sum(m&wrong)),harm=int(np.sum(m&~wrong)))
    groups={"tabicl":dissent["scored_59334900"]|dissent["tabicl_sensitive_native"]|dissent["tabicl_invariant_native"],
            "grande":dissent["grande_leaf"]|dissent["grande_tree"],
            "conformity":np.logical_or.reduce([v for k,v in dissent.items() if k.startswith("conformity")])}
    changes=np.stack(list(groups.values())).sum(0)
    independent_leaf=dissent["grande_leaf"]&~dissent["grande_tree"]
    stable_ranks=dissent["conformity_real"]&dissent["conformity_real_reversed"]
    report=dict(reference=59334900,prior_unreached=int(np.sum(wrong&unanimous)),prior_still_unanimous=int(unanimous.sum()),
                forecast={k:measures(v) for k,v in dissent.items()},families={k:measures(v) for k,v in groups.items()},
                one_or_more_families=measures(changes>=1),two_or_more_families=measures(changes>=2),
                grande_leaf_excluding_tree=measures(independent_leaf),both_calibration_splits=measures(stable_ranks),
                surviving_unreached=int(np.sum(wrong&unanimous&(changes==0))),cohorts={},
                scope="Retrospective held-booking inventory. Counts concern the passengers for whom all 59 historical forecasts and every available previous additional forecast agreed. Some previous pilots cover only selected passengers. Native class votes and book-calibrated readouts are measured without using the held label to select individual actions; the label is needed to count corrections and harm. These historical splits have informed model research.")
    for name in frame.cohort.unique():
        cohort=frame.cohort.to_numpy()==name
        report["cohorts"][name]=dict(previous=int(np.sum(unanimous&wrong&cohort)),
                                     remaining=int(np.sum(unanimous&wrong&cohort&(changes==0))),
                                     **measures(cohort&(changes>0)))
    return report, ids[:n][known], old_vote, unanimous & (changes == 0)


def main():
    report, _, _, _ = coverage()
    path=ROOT/"reports/error_coverage_d04/afternoon_native_families.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(report["one_or_more_families"],report["two_or_more_families"],report["surviving_unreached"])


if __name__=="__main__":
    main()
