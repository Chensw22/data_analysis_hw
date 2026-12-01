"""Align the sixth verified equal public leader and locate the error support shared with the earlier five."""
import hashlib
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART,ROOT
from export_supported_context_and_consensus_d01 import NAME,actions
from five_scored_releases_d01 import load as fifth
from inventory_support_model_disagreements_d01 import OUT as FRONTIER
from pool_aligned_spatial_and_weighted_models_d01 import OUT as MODELS
from verify_relevance_of_context_bookings_d01 import OUT as SUPPORT,TAGS

REPORT = ROOT/'reports/nov23_matched_learning_curve/six_scored_releases_d01.json'


def load():
    ids,y,b,known,later,five,_=fifth()
    n=len(y)
    with np.load(FRONTIER/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        np.testing.assert_array_equal(b,a['parent'])
        region,still=a['previous'],a['unreached']
    geometry,models=[],[]
    for tag in TAGS:
        with np.load(SUPPORT/f'{tag}.npz') as a,np.load(MODELS/f'{tag}.npz') as z:
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(ids,z['ids'])
            geometry.append(a['geometry'])
            models.append(z['two_votes'])
    flipped=actions(dict(geometry=np.stack(geometry),models=np.stack(models),region=region))
    current=b^flipped
    report=ROOT/'reports'/NAME
    source=ART/NAME/'submission.csv'
    receipt,=list((report/'online_attempts').glob('*.json'))
    official=json.loads(receipt.read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest==official['file_sha256']==json.loads((report/'manifest.json').read_text())['sha256']
    assert str(official['submission_ref'])=='59194640' and official['evaluation']['Status']=='COMPLETE'
    assert float(official['evaluation']['Public Score'])==.82534
    submission=pd.read_csv(source)
    np.testing.assert_array_equal(submission.PassengerId,ids[n:])
    np.testing.assert_array_equal(submission.Transported,current[n:])
    assert np.sum(known&(current[:n]==y))==7140
    same=five&~flipped
    return ids,y,current,known,later,same,still&same


def run():
    ids,y,base,known,later,same,unreached=load()
    n=len(y)
    old=fifth()[2]
    changed=old!=base
    parts={}
    for name,area in dict(six_agree=same,six_and_no_new_objection=unreached).items():
        select=known&area[:n]
        parts[name]=dict(local=int(select.sum()),correct=int(((base[:n]==y)&select).sum()),
                         errors=int(((base[:n]!=y)&select).sum()),test=int(area[n:].sum()))
    report=dict(reference=59194640,previous=59142971,public_score=.82534,local_rows=int(known.sum()),
                local_correct=int((known&(base[:n]==y)).sum()),local_accuracy=np.mean(base[:n][known]==y[known]),
                test_changes=int(changed[n:].sum()),populations=parts)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    run()
