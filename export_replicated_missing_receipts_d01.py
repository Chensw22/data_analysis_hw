"""Freeze the five-replay majority of matched-donor bill corrections."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from complete_joint_manifest_fields_d01 import OUT as FIRST, TAGS as ORIGINAL, manifest
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from export_supported_context_and_consensus_d01 import NAME as PARENT
from replicate_missing_receipt_donors_d01 import OUT as SECOND, TAGS as REPEAT, decision
from six_scored_releases_d01 import load
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_d01_replicated_missing_receipts'


def replay(packet):
    parent = packet['parent']
    changes = packet['votes'].sum(0) >= 3
    return np.where(changes, np.where(parent==.5,np.nextafter(.5,0),1-parent), parent)


def run():
    ids,y,b,known,late,same,_=load()
    n=len(y)
    files=[pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')]
    raw,_=manifest(pd.concat(files,ignore_index=True))
    has_gap=~np.isfinite(raw[:,-5:]).all(1)
    votes=[]
    for folder,tags in ((FIRST,ORIGINAL),(SECOND,REPEAT)):
        for tag in tags:
            with np.load(folder/f'{tag}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids)
                np.testing.assert_array_equal(z['y'],y)
                votes.append(decision(z['scores'],b,has_gap))
    votes=np.stack(votes)
    selected=votes.sum(0)>=3
    with np.load(SECOND/'actions.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['majority'],selected)
    wrong=b[:n]!=y
    result=dict(all=count(selected[:n],known,wrong),common=count(selected[:n],known&same[:n],wrong),
                late=count(selected[:n],late,wrong),test=int(selected[n:].sum()))
    assert result['all']=={'fixed':8,'harmed':0} and result['test']==7
    order=np.array([i[:4] for i in ids[:n]])
    test=files[1]
    np.testing.assert_array_equal(test.PassengerId,ids[n:])
    parent,actual,digest=source(PARENT,test)
    np.testing.assert_array_equal(actual,b[n:])
    out=ART/NAME
    out.mkdir(exist_ok=True)
    model=out/'inputs.npz'
    packet=dict(ids=ids[n:],parent=parent,votes=votes[:,n:])
    np.savez_compressed(model,**packet)
    prediction=replay(packet)
    with np.load(model) as z:
        reloaded=replay(z)
    np.testing.assert_array_equal(reloaded,prediction)
    np.testing.assert_array_equal((prediction>=.5)!=actual,selected[n:])
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=reloaded)
                 ).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(r.read_text()).get('file_sha256')==check['sha256']
                   for r in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (out,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=n,
            model_sha256=sha256(model),reload_difference=0,changed=result['test']))
        write(folder/'selection.json',dict(version=version,local=result,
            baseline_accuracy=float(np.mean((b[:n]==y)[known])),
            local_accuracy=float(np.mean(((b[:n]^selected[:n])==y)[known])),
            protocol_counts={tag:count(v[:n],known,wrong) for tag,v in zip(ORIGINAL+REPEAT,votes,strict=True)},
            order_bootstrap=paired_order_uncertainty(order,known,selected[:n],wrong),
            method='If a receipt has a missing charge, both the nearest complete donor and the expectation over '
                   '16 matched donors must oppose the published release while the native and random-donor '
                   'controls agree. Require three of five held-booking replays. The missing-charge subgroup '
                   'was chosen after the original three local runs; two more partitions refit all models.'))
    print(result,check)


if __name__=='__main__':
    run()
