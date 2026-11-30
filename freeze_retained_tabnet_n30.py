"""Freeze the previously calibrated whole-roster TabNet objection on three-winner agreement."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART,ROOT
from cabin_basket_champion_n29 import source
from directional_foundation_transfer_n27 import calibrate
from full_roster_booking_validation_n23 import data
from kaggle_workflow import sha256,validate_submission
from repeated_archive_misses_n26 import cohort
from route_consensus_age_receipt_n30 import NAME as PARENT

NAME='proposal_n30_retained_tabnet'
OLD='proposal_n27_directional_foundation'
LEADERS=('proposal_n29_cabin_basket_concordance','proposal_n29_missing_age_distribution',PARENT)
REPORT=ROOT/'reports/nov23_matched_learning_curve/archived_nonzero_mechanisms_review_n30.json'


def replay(z):
    base=z['soft']>=.5
    vote=(z['risk'][:,None]>=z['cuts'][:,z['historical_base'].astype(int)].T).sum(1)>4
    active=(z['leaders']==base[:,None]).all(1)&(base==z['old_parent'])&(z['historical_base']==z['old_parent'])&vote
    return np.where(active,np.where(z['soft']==.5,np.nextafter(.5,0),1-z['soft']),z['soft'])


def dump(path,values):path.write_text(json.dumps(values,indent=2)+'\n')


def run():
    train,y,g,fold=data();n=len(y)
    test=pd.read_csv(ROOT/'data/raw/test.csv')
    ids=np.r_[train.PassengerId.to_numpy(str),test.PassengerId.to_numpy(str)]
    soft,latest,dig=source(PARENT,test)
    winners=np.column_stack([source(s,test)[1] for s in LEADERS])
    with np.load(ART/'nov27_outsider_directional/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y);np.testing.assert_array_equal(z['f'],fold)
        old=z['parent'];net=z['tabnet'];raw_flags=z['TabNet_retained_random'][n:]
        np.testing.assert_array_equal(raw_flags,z['TabNet_retained_ordered'][n:])
    np.testing.assert_array_equal(old[n:],source(OLD,test)[1])
    with np.load(ART/'nov27_dissent_likelihood_transfer/aligned.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids);np.testing.assert_array_equal(z['y'],y)
        pre=z['first']
    known=cohort(train,y,fold)[2]
    risk=np.where(pre,1-net.mean(1),net.mean(1))
    cuts=np.stack([calibrate(risk,pre,y,np.flatnonzero(known&(fold==i)),1.) for i in range(8)])
    majority=(risk[n:,None]>=cuts[:,pre[n:].astype(int)].T).sum(1)>4
    np.testing.assert_array_equal(majority&(pre[n:]==old[n:]),raw_flags)
    packet=dict(ids=ids[n:],soft=soft,leaders=winners,old_parent=old[n:],historical_base=pre[n:],risk=risk[n:],cuts=cuts)
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz';np.savez_compressed(model,**packet)
    p=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(p,again)
    expected=raw_flags&(winners==latest[:,None]).all(1)&(latest==old[n:])
    np.testing.assert_array_equal(expected,(p>=.5)!=latest)
    csv=out/'submission.csv';pd.DataFrame(dict(PassengerId=ids[n:],Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=p,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    chk=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert chk['sha256']=='bf64e81cc95390b7258ace3f2aa2bc9104b62dc7120c8ca0b44fdf11ca4a29be'
    prev={json.loads(r.read_text()).get('file_sha256') for r in (ROOT/'reports').glob('*/online_attempts/*.json') if r.parents[1].name!=NAME}
    assert chk['sha256'] not in prev
    note=json.loads(REPORT.read_text())['models']['nov27_outsider_directional/TabNet_retained']
    assert note['test_sha']==chk['sha256'] and note['identical_test']
    counts=np.count_nonzero(winners!=(p>=.5)[:,None],axis=0)
    np.testing.assert_array_equal(counts,[22,30,16])
    version=NAME.removeprefix('proposal_')
    manifest=dict(**chk,version=version,parents={PARENT:dig},changed=16,training_rows=n,model_sha256=sha256(model),reload_difference=0)
    selection=dict(version=version,source='nov27_outsider_directional/TabNet_retained',paired=note['splits'],
        hypothesis='Use majority support from eight historical class-conditional TabNet thresholds only if the historical and all three current leaders retain the same side.',
        votes_against_parents=dict(zip(LEADERS,counts.tolist())),official_hashes_checked=len(prev),
        source_sha256=sha256(ART/'nov27_outsider_directional/aligned.npz'),
        limitation='The random and ordered calibration fits reuse the base neural training folds and labels. They are not independent retraining of TabNet.')
    for d in [out,ROOT/'reports'/NAME]:
        d.mkdir(exist_ok=True);dump(d/'manifest.json',manifest);dump(d/'selection.json',selection)
    print(chk,counts.tolist(),len(prev),flush=True)


if __name__=='__main__':run()
