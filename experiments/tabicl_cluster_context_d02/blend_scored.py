"""Average the recovered historical-vote and four-view TabICL forecasts on the same passengers."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member,verified_packet

VERSION = "rank_first_historical_tabicl_average"


def main():
    ids,y,parent,known,late = load_four_member()
    n = len(y)
    first,second = parent.copy(), np.full(len(ids),np.nan)
    with np.load(ART / "ancestral_nine_amplitude_d03/sources.npz") as source:
        np.testing.assert_array_equal(ids,source["ids"])
        take = source["gate"] & source["hard_nine"]
        first[take] = expit(logit(np.clip(parent[take],1e-15,1-1e-15)) + np.where(source["old"][take],1.,-1.)
                            * np.log(2.) * (np.abs(2*source["nine"][take]-1)-1))
    directory = ART / "tabicl_four_view_d03"
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids,design["ids"])
        fold = design["folds"][0,:n]
    for k in ("fold0","fold1","fold2","fold3","fold4","full"):
        with np.load(directory/f"{k}_ordinary.npz") as z:
            rows,ordinary = z["query"],z["p"]
        expected = np.arange(n,len(ids)) if k == "full" else np.flatnonzero(known & (fold==int(k[-1])))
        np.testing.assert_array_equal(rows,expected)
        local = np.full(len(rows),np.nan)
        for region in range(6):
            with np.load(directory/f"{k}_cluster{region}.npz") as z:
                q = z["query"]
                slot = np.searchsorted(rows,q)
                np.testing.assert_array_equal(rows[slot],q)
                assert np.isnan(local[slot]).all()
                local[slot] = z["p"]
        assert np.isfinite(local).all()
        second[rows] = replay(parent[rows],ordinary,local,.5,1e-7)
    names = [("proposal_rank_first_recovered_nine_amplitude","59293243",first),
             ("proposal_rank_first_four_view_tabicl","59295372",second)]
    sources = {}
    for name,ref,p in names:
        path,csv = verified_packet(name,"prediction_packet.npz",ref,"0.83376")
        saved = pd.read_csv(ART/name/"test_probabilities.csv",converters={"probability":float})
        np.testing.assert_array_equal(csv.PassengerId,ids[n:])
        np.testing.assert_array_equal(csv.Transported,p[n:]>=.5)
        np.testing.assert_array_equal(saved.probability,p[n:])
        sources[ref] = sha256(path)
    p = (first+second)/2
    scopes = dict(all=known,later=late,**{f"fold{k}":known & (fold==k) for k in range(5)})
    results = {name:{k:comparison(y[m],a[:n][m],p[:n][m]) for k,m in scopes.items()}
               for name,a in (("parent",parent),("historical",first),("tabicl",second))}
    changes = {name:int(np.sum((p[n:]>=.5)!=(a[n:]>=.5)))
               for name,a in (("parent",parent),("historical",first),("tabicl",second))}
    evidence = dict(version=VERSION,method="Equal probability average of the two independently fitted forecasts.",
                    source_packets=sources,results=results,test_changes=changes)
    report = ROOT / "reports/tabicl_four_view_d03/scored_average.json"
    report.write_text(json.dumps(evidence,indent=2)+"\n")
    print(changes, {k:(v["all"]["net"],v["later"]["net"]) for k,v in results.items()},flush=True)
    if results["parent"]["all"]["net"] <= 0 or results["parent"]["later"]["net"] < 0:
        return
    name = "proposal_" + VERSION
    folder,signed = ART/name,ROOT/"reports"/name
    for dest in (folder,signed):
        dest.mkdir(exist_ok=True)
    packet = folder/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[n:],historical=first[n:],tabicl=second[n:])
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids[n:],z["ids"])
        restored = (z["historical"]+z["tabicl"])/2
    np.testing.assert_array_equal(restored,p[n:])
    csv = folder/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=restored>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=p[n:],reload_probability=restored)).to_csv(
        folder/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,
                    changed=changes["parent"],model_sha256=sha256(packet),reload_difference=0)
    for dest in (folder,signed):
        for filename,contents in (("manifest",manifest),("selection",evidence)):
            (dest/f"{filename}.json").write_text(json.dumps(contents,indent=2)+"\n")


if __name__ == "__main__":
    main()
