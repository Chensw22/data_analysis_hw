"""Export repeated corrections from actual TabICL support and cross-architecture agreement."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from export_receipt_and_consensus_review_n30 import NAME as PARENT
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as HISTORY
from pool_aligned_spatial_and_weighted_models_d01 import OUT as MODELS
from verify_relevance_of_context_bookings_d01 import OUT as SUPPORT,TAGS
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_d01_supported_context_and_consensus'


def actions(packet):
    votes = np.where(packet['region'],packet['models'],packet['geometry'])
    return votes.sum(0)>=2


def replay(packet):
    p=packet['parent']
    return np.where(actions(packet),np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    ids,y,b,known,later,_,_=load()
    n=len(y)
    with np.load(HISTORY/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        np.testing.assert_array_equal(b,a['parent'])
        region=a['new']
    geometry=[]
    models=[]
    for tag in TAGS:
        with np.load(SUPPORT/f'{tag}.npz') as a,np.load(MODELS/f'{tag}.npz') as z:
            for record in (a,z):
                np.testing.assert_array_equal(ids,record['ids'])
                np.testing.assert_array_equal(y,record['y'])
            geometry.append(a['geometry'])
            models.append(z['two_votes'])
    geometry,models=np.stack(geometry),np.stack(models)
    votes=np.where(region,models,geometry)
    final=actions(dict(region=region,geometry=geometry,models=models))
    wrong=y!=b[:n]
    def score(v):
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),
                    remaining=count(v[:n],known&region[:n],wrong),test=int(v[n:].sum()),
                    test_remaining=int((v[n:]&region[n:]).sum()))
    validation={tag:score(v) for tag,v in zip(TAGS,votes,strict=True)}
    results=score(final)
    assert results['all']==dict(fixed=18,harmed=9) and results['remaining']==dict(fixed=6,harmed=3)
    test=pd.read_csv(ROOT/'data/raw/test.csv')
    np.testing.assert_array_equal(ids[n:],test.PassengerId)
    p,actual,digest=source(PARENT,test)
    np.testing.assert_array_equal(actual,b[n:])
    out=ART/NAME
    out.mkdir(exist_ok=True)
    model=out/'inputs.npz'
    packet=dict(ids=ids[n:],parent=p,models=models[:,n:],geometry=geometry[:,n:],region=region[n:])
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as a:
        restored=replay(a)
    np.testing.assert_array_equal(pred,restored)
    np.testing.assert_array_equal((pred>=.5)!=actual,final[n:])
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=restored)).to_csv(out/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    for receipt in (ROOT/'reports').glob('*/online_attempts/*.json'):
        if receipt.parent.parent.name!=NAME and json.loads(receipt.read_text()).get('file_sha256')==checked['sha256']:
            raise ValueError(f'Already scored as {receipt}')
    version=NAME.removeprefix('proposal_')
    order=np.array([s[:4] for s in ids[:n]])
    for folder in (out,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**checked,version=version,parents={PARENT:digest},training_rows=n,
            model_sha256=sha256(model),reload_difference=0,changed=int(final[n:].sum())))
        write(folder/'selection.json',dict(version=version,local=results,individual_protocols=validation,
              parent_accuracy=float(np.mean(b[:n][known]==y[known])),
              local_accuracy=float(np.mean((b[:n]^final[:n])[known]==y[known])),
              order_bootstrap=paired_order_uncertainty(order,known,final[:n],wrong),
              method='Exploratory routing chosen after inspecting local labels. In the fixed 539-error cohort '
              'require at least two of three architectures and an intervention crossing. Elsewhere use a '
              'booking-disjoint estimate that local TabICL support beats random support, using observable '
              'distances. Require a per-passenger majority across three whole-booking partitions. '
              'Each individual partition lost locally; repeated votes alone showed a net gain.'))
    print(results,checked,flush=True)


if __name__=='__main__':
    run()
