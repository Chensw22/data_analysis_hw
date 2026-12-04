"""Run the native 16-view region expert on exactly the two co-leading model contexts."""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_learned_eight_d04 import run as eight
from experiments.tabicl_row_representation_d03.run import estimator, four
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, verified_packet

OUT=ART/"tabicl_sixteen_learned_d04"
REPORT=ROOT/"reports"/OUT.name
VERSION="rank_first_sixteen_learned_tabicl_regions"
DECISION=REPORT/"online_decision.json"


def forecast(tag, ids, y, base, champion):
    x, truth, roster, train, q, _, supports, route, geometry_hash = inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    q8, ordinary, regional8, score8=eight.fold(tag,ids,y,base,champion)
    np.testing.assert_array_equal(q8,q)
    regional16=np.full(len(q),np.nan)
    packets={}
    for c,s in enumerate(supports):
        ix=route==c
        ask=q[ix]
        src=eight.OLD/f"{tag}_cluster{c}.npz"
        with np.load(src) as z:
            np.testing.assert_array_equal(z["query"],ask)
            np.testing.assert_array_equal(z["support"],s)
        assert len(np.unique(s))==2048 and np.isin(s,train).all()
        path=OUT/f"{tag}_region{c}.npz"
        if not path.is_file():
            p=np.empty(len(ask))
            if len(ask):
                model=estimator(16,False)
                model.fit(x.iloc[s],y[s])
                np.testing.assert_array_equal(model.classes_,[0,1])
                for i in range(0,len(ask),256):
                    batch=ask[i:i+256]
                    p[i:i+len(batch)]=model.predict_proba(x.iloc[batch])[:,1]
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,ids=ids[ask],q=ask,support=ids[s],labels=y[s],p=p,
                                geometry=geometry_hash,source=sha256(src),members=16)
            tmp.replace(path)
        with np.load(path) as z:
            for key,expected in (("ids",ids[ask]),("q",ask),("support",ids[s]),("labels",y[s]),
                                 ("source",sha256(src)),("geometry",geometry_hash),("members",16)):
                np.testing.assert_array_equal(z[key],expected)
            regional16[ix]=z["p"]
        packets[path.name]=sha256(path)
    assert np.isfinite(regional16).all() and ((regional16>=0)&(regional16<=1)).all()
    score=replay(base[q],ordinary,regional16,.5,1e-7)
    return q,ordinary,regional8,regional16,score8,score,packets


def main(task):
    assert sha256(four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    ids,y,champ,known,late=load_crossed_region()
    roster,truth,base,mask,hold=load_eight_region()
    for a,b in ((roster,ids),(truth,y),(mask,known),(hold,late)):
        np.testing.assert_array_equal(a,b)
    packet,csv=verified_packet("proposal_rank_first_eight_learned_tabicl_regions","prediction_packet.npz",
                               "59327057","0.83493")
    with np.load(packet) as anchor:
        np.testing.assert_array_equal(anchor["ids"],ids[len(y):])
    if task=="export":
        q,ordinary,_,local,score8,p,files=forecast("full",ids,y,base,champ)
        np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
        np.testing.assert_array_equal(csv.Transported,score8>=.5)
        decision=json.loads(DECISION.read_text())
        result=dict(decision=decision,decision_sha256=sha256(DECISION),source_packets=files,
                    changed_vs_59326492=int(((champ[q]>=.5)!=(p>=.5)).sum()),
                    changed_vs_59327057=int(((score8>=.5)!=(p>=.5)).sum()))
        freeze(ids[q],base[q],ordinary,local,p,result,version=VERSION)
        print("frozen",result["changed_vs_59326492"],result["changed_vs_59327057"],flush=True)
        return
    report=dict(reference=[59326492,59327057],folds={})
    all_p=np.full((4,len(y)),np.nan)
    for k in (4,0,1,2,3):
        q,_,native8,native16,score8,p,_=forecast(f"fold{k}",ids,y,base,champ)
        all_p[:,q]=[native8,native16,score8,p]
        obs=np.isfinite(all_p[3])
        report["folds"][k]=dict(vs4=comparison(y[q],champ[q],p),vs8=comparison(y[q],score8,p))
        report["vs4"]=comparison(y[obs],champ[:len(y)][obs],all_p[3,obs])
        report["vs8"]=comparison(y[obs],all_p[2,obs],all_p[3,obs])
        report["native"]=comparison(y[obs],all_p[0,obs],all_p[1,obs])
        report["late_vs4"]=comparison(y[late],champ[:len(y)][late],all_p[3,late])
        if k==3:
            np.testing.assert_array_equal(known,obs)
        report["complete"]=k==3
        (REPORT/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["vs4"]["net"],report["vs8"]["net"],flush=True)


if __name__=="__main__":
    assert sys.argv[1:] in (["export"],["validation"])
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main(sys.argv[1])
