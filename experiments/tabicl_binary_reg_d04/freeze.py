"""Freeze the Bernoulli regression-mean exploratory forecast after independent replication."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region
from kaggle_workflow import sha256

TAG="tabicl_binary_reg_d04"
VERSION="rank_first_tabicl_bernoulli_regression_mean"
REPORT=ROOT/"reports"/TAG


def main():
    pilot=json.loads((REPORT/"pilot.json").read_text())
    five=json.loads((REPORT/"five.json").read_text())
    assert not pilot["eligible"] and not five["eligible"]
    assert pilot["pooled"]["transferred_mean"]["net"]>0
    assert five["replication"]["transferred_mean"]["net"]>0 and five["pooled"]["transferred_mean"]["net"]>0
    ids,y,parent,known,later=load_crossed_region()
    q=np.arange(len(y),len(ids))
    native=ART/TAG/"full.npz"
    ordinary=ART/"tabicl_four_view_d03/full_ordinary.npz"
    source=ART/"tabicl_cluster_context_d02/full_ordinary.npz"
    with np.load(native) as f,np.load(ordinary) as c,np.load(source) as z:
        for actual,expected in ((f["query"],q),(c["query"],q),(f["query_ids"],ids[q]),
                                (f["support"],z["support"]),(f["support_ids"],z["support_ids"]),
                                (f["support_labels"],y[z["support"]])):
            np.testing.assert_array_equal(actual,expected)
        assert len(np.unique(f["support"]))==2048 and int(f["support"].max())<len(y)
        assert str(c["source_hash"])==sha256(source)
        old,new=np.clip(c["p"],.001,.999),np.clip(f["raw_mean"],.001,.999)
    probability=replay(parent[q],old,new,.5,1e-7)
    text=pd.DataFrame(dict(PassengerId=ids[q],Transported=probability>=.5)).to_csv(index=False)
    import hashlib
    digest=hashlib.sha256(text.encode()).hexdigest()
    prior=[p for p in (ROOT/"reports").glob("*/online_attempts/*.json")
           if json.loads(p.read_text()).get("file_sha256")==digest]
    assert not prior and np.any((parent[q]>=.5)!=(probability>=.5))
    support_size=2048
    evidence=dict(reference=59326492,source="TabICLv2 regressor against identity Bernoulli targets. Clip the native mean and paired classification ordinary probabilities at .001, apply half log-odds difference to 59326492 with its 1e-7 numerical margin.",status="exploratory_after_replication",validation=five,pilot=pilot,
                  limitation="The initial two-fold gate requiring both positive native and final accuracy failed. Follow-up replication of the positive final contrast over three unused folds confirmed a small gain. The CDF diagnostic did not select the forecast.",
                  training_pool=len(y),support_size=support_size,files={str(p.relative_to(ROOT)):sha256(p) for p in (native,ordinary,source,REPORT/"release.json",REPORT/"pilot.json",REPORT/"five.json")})
    freeze(ids[q],parent[q],old,new,probability,evidence,version=VERSION)
    doc=ROOT/"reports"/("proposal_"+VERSION)
    assert json.loads((doc/"manifest.json").read_text())["sha256"]==digest
    print(digest,int(np.sum((parent[q]>=.5)!=(probability>=.5))),flush=True)


if __name__=="__main__":
    main()
