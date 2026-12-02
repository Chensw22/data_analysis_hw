"""Replace the deployed retrieval contribution while replaying scored submission 59257434."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scored_context_incumbent import load


def run(stage):
    ids,y,champion,known,later=load()
    with np.load(ROOT/f"artifacts/causilo_leaf_context_d02/{stage}_aligned.npz") as z:
        np.testing.assert_array_equal(ids[:len(y)],z["ids"])
        np.testing.assert_array_equal(known,z["known"])
        evaluated=z["evaluated"]
        delta=logit(np.clip(z["supervised"],1e-7,1-1e-7))-logit(np.clip(z["unsupervised"],1e-7,1-1e-7))
    leader=champion[:len(y)]
    candidate=expit(logit(np.clip(leader,1e-7,1-1e-7))+.5*delta)
    result={"stage":stage,"reference":"59257434","weight":.5,"results":{}}
    for pop,mask in {"known":known,"early":known&~later,"later":later}.items():
        rows=mask&evaluated
        old=(leader[rows]>=.5)==y[rows]
        new=(candidate[rows]>=.5)==y[rows]
        result["results"][pop]={"rows":int(rows.sum()),"repairs":int((new&~old).sum()),"damage":int((old&~new).sum()),
                                "correct_before":int(old.sum()),"correct_after":int(new.sum())}
    (ROOT/f"reports/causilo_leaf_context_d02/{stage}_59257434.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("screen","all_folds"))
    run(parser.parse_args().stage)
