"""Swap the two disjoint calibration/readout booking sets and average both correction estimates."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_conformity_ranks_d04.run import OUT,REPORT,forecast
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_label_sensitive


def main():
    ids,y,best,known,later = load_label_sensitive()
    n=len(y)
    df=pd.concat([pd.read_csv(ROOT/f"data/raw/{s}.csv",usecols=["PassengerId","HomePlanet","CryoSleep"])
                  for s in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(df.PassengerId,ids)
    states=(df.HomePlanet.fillna("?")+"/"+df.CryoSleep.map({True:"S",False:"A"}).fillna("?")).to_numpy(str)
    output=np.full((5,n),np.nan)
    report=dict(reference=59334900,folds={},
                method="Keep the original native donor geometry and swap the calibration and readout bookings. Refit both real-label and displaced-label readouts in that direction. Average the two real log-odds predictions and the two control log-odds predictions before transfer. The two fits use the same outer splits and provide a stability check, not a second independent test.",
                gate="Freeze the cross-fitted candidate if both the swapped-only and cross-fitted transfer gain over 59334900, native cross-fitted accuracy improves, and the late fold does not decline or three folds improve.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        q,real2,control2,_=forecast(tag,ids,y,states,reverse_roles=True)
        with np.load(OUT/f"{tag}.npz") as first,np.load(OUT/f"{tag}_reversed.npz") as second:
            for key in ("q","ids","donors","geometry"):
                np.testing.assert_array_equal(first[key],second[key])
            np.testing.assert_array_equal(first["calibration"],second["readout"])
            np.testing.assert_array_equal(first["readout"],second["calibration"])
            real1,control1=first["real"],first["control"]
        def mean_odds(a,b):
            return expit((logit(a.clip(1e-7,1-1e-7))+logit(b.clip(1e-7,1-1e-7)))/2)
        real,control=mean_odds(real1,real2),mean_odds(control1,control2)
        single=replay(best[q],control1,real1,.25,1e-7)
        swap=replay(best[q],control2,real2,.25,1e-7)
        cross=replay(best[q],control,real,.25,1e-7)
        np.testing.assert_allclose(cross,mean_odds(single,swap),atol=3e-7,rtol=1e-6)
        if k=="full":
            def changes(p): return (p>=.5)!=(best[q]>=.5)
            report["test"]=dict(single=int(changes(single).sum()),swapped=int(changes(swap).sum()),
                                both=int((changes(single)&changes(swap)).sum()),averaged=int(changes(cross).sum()))
            if report["eligible"]:
                freeze(ids[q],best[q],control,real,cross,report,version="rank_first_crossfit_conformity_ranks",weight=.25)
                single_csv=ART/"proposal_rank_first_booking_conformity_ranks/submission.csv"
                crossfit_csv=ART/"proposal_rank_first_crossfit_conformity_ranks/submission.csv"
                same=single_csv.read_bytes()==crossfit_csv.read_bytes()
                assert same==np.array_equal(single>=.5,cross>=.5)
                report["exports"]=dict(original_sha256=sha256(single_csv),crossfit_sha256=sha256(crossfit_csv),
                                       distinct_submission_files=1 if same else 2)
        else:
            output[:,q]=[single,swap,cross,control,real]
            report["folds"][k]=comparison(y[q],best[q],cross)
            if k==3:
                assert np.array_equal(known,np.isfinite(output[0]))
                for i,name in enumerate(("original","swapped","crossfit")):
                    report[name]=comparison(y[known],best[:n][known],output[i,known])
                report["native"]=comparison(y[known],output[3,known],output[4,known])
                report["later"]=comparison(y[later],best[:n][later],output[2,later])
                a=(output[0,known]>=.5)!=(best[:n][known]>=.5)
                b=(output[1,known]>=.5)!=(best[:n][known]>=.5)
                report["held_changes_both_directions"]=int((a&b).sum())
                count=sum(d["net"]>0 for d in report["folds"].values())
                report["eligible"]=min(report[v]["net"] for v in ("swapped","crossfit","native"))>0 and (report["later"]["net"]>=0 or count>=3)
    (REPORT/"crossfit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["eligible"],report["swapped"]["net"],report["crossfit"]["net"],report["test"])


if __name__=="__main__":
    with threadpool_limits(1):
        main()
