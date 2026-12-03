"""Join saved held-booking runs without loading the large checkpoint."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import ART,load_four_member

HERE=ART/"xiaomi_tabldm_d03"
REPORT=ROOT/"reports/xiaomi_tabldm_d03"


def main():
    ids,y,champ,known,later=load_four_member()
    result=dict(publisher_code="https://github.com/xiaomi-research/xiaomi-tabldm/tree/90028eb0f2abb24c21a132abe73e42b957785362",
                publisher_weights="https://huggingface.co/occams/Xiaomi-TabLDM/tree/d3d99bb87f698410ad489185bb3eccafbf48d7fe/checkpoints",
                version="0.1.0",license="Apache-2.0",reference=59260190,
                settings="FP32 on CPU, seed 441, two threads, cached logits, one or four native members with enhance_candidates=False. Four-member contexts use all eligible training bookings in each pre-existing fold. Single-member contexts match the cached 2048-passenger Causilo classifier.",
                cohorts={})
    for name,file_prefix,base_key,parent_key in [("single_2048","fold","matched","champion"),("four_all","full4_","base","parent")]:
        pieces=[]
        runtime=[]
        idx=pd.Index(ids[:len(y)])
        for k in range(5):
            path=HERE/f"{file_prefix}{k}.npz"
            if path.exists():
                with np.load(path) as z:
                    rows=idx.get_indexer(z["ids"])
                    assert np.all(rows>=0) and known[rows].all()
                    np.testing.assert_array_equal(champ[rows],z[parent_key])
                    pieces.append((rows,z[base_key],z["native"],z["revised"]))
                metrics=json.loads((REPORT/f"{'' if name=='single_2048' else 'full4_'}{k}.json").read_text())
                runtime.append(metrics.get("runtime",metrics)["seconds"])
        if not pieces:
            continue
        rows,base,native,revised=map(np.concatenate,zip(*pieces))
        assert len(np.unique(rows))==len(rows)
        comparisons=dict(raw_vs_matched=comparison(y[rows],base,native),
                         half_replacement_vs_champion=comparison(y[rows],champ[rows],revised),
                         runtime_seconds=sum(runtime))
        if name=="four_all":
            first=[]
            for k in range(5):
                if (HERE/f"full4_{k}.npz").exists():
                    with np.load(HERE/f"fold{k}.npz") as z: first.append(z["native"])
            comparisons["vs_one_member_same_queries"]=comparison(y[rows],np.concatenate(first),native)
        result["cohorts"][name]=comparisons
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    for name,d in result["cohorts"].items():
        print(name,{key:(v["correct_before"],v["correct_after"],v["net"]) for key,v in d.items() if isinstance(v,dict)})


if __name__=="__main__":
    main()
