"""Export matched-donor corrections recurring across five complete booking allocations."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from export_receipt_and_consensus_review_n30 import NAME as PARENT
from five_scored_releases_d01 import load
from match_transport_within_receipts_d01 import OUT
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_d01_paid_balanced_matches'


def corrections(packet):
    either = (packet['pooled'].sum(0) >= 3) | (packet['within_basket'].sum(0) >= 3)
    return packet['eligible'] & either


def replay(packet):
    p = packet['parent']
    return np.where(corrections(packet), np.where(p == .5,np.nextafter(.5,0),1-p),p)


def main():
    ids,y,b,known,later,five,hard = load()
    n = len(y)
    with np.load(OUT/'votes.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        np.testing.assert_array_equal(b,a['reference'])
        packet = dict(pooled=a['previous_corroborated'],within_basket=a['within_basket'],eligible=five & a['paid'])
    flag = corrections(packet)
    wrong = y != b[:n]
    results = {k:count(flag[:n],mask,wrong) for k,mask in dict(all=known,earlier=known & ~later,
                                                               later=later,shared=known & hard[:n]).items()}
    test = pd.read_csv(ROOT/'data/raw/test.csv')
    p,actual,digest = source(PARENT,test)
    np.testing.assert_array_equal(test.PassengerId, ids[n:])
    np.testing.assert_array_equal(actual,b[n:])
    assert results['all']==dict(fixed=20,harmed=16) and flag[n:].sum()==17
    acc = np.mean((b[:n] ^ flag[:n])[known] == y[known])
    parent_accuracy = np.mean(b[:n][known] == y[known])
    assert acc > .83 and acc > parent_accuracy
    out = ART/NAME
    out.mkdir(exist_ok=True)
    test_packet = dict(pooled=packet['pooled'][:,n:],within_basket=packet['within_basket'][:,n:],
                       eligible=packet['eligible'][n:],parent=p,ids=ids[n:])
    model = out/'inputs.npz'
    np.savez_compressed(model,**test_packet)
    prediction = replay(test_packet)
    with np.load(model) as a:
        reload = replay(a)
    np.testing.assert_array_equal(prediction,reload)
    np.testing.assert_array_equal((prediction>=.5)!=actual,flag[n:])
    csv = out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=reload)).to_csv(
        out/'test_probabilities.csv',index=False)
    checked = validate_submission(csv,ROOT/'data/raw/test.csv')
    for receipt in (ROOT/'reports').glob('*/online_attempts/*.json'):
        if receipt.parent.parent.name != NAME and json.loads(receipt.read_text()).get('file_sha256') == checked['sha256']:
            raise ValueError(f'Already scored as {receipt}')
    version = NAME.removeprefix('proposal_')
    paired = paired_order_uncertainty(np.array([i[:4] for i in ids[:n]]),known,flag[:n],wrong)
    for folder in (out,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**checked,version=version,training_rows=n,changed=17,parents={PARENT:digest},
                                          model_sha256=sha256(model),reload_difference=0))
        write(folder/'selection.json',dict(version=version,local=results,local_accuracy=acc,parent_accuracy=parent_accuracy,
                  order_bootstrap=paired,method='Exploratory same-file comparison across all five-leader agreement '
                  'passengers with recorded positive spending. Three of five fits must support either the pooled '
                  'label+residual transport rule or the basket-conditioned transport rule. Area and combination '
                  'were selected after local exploration. Individual new folds can lose against the incumbent.'))
    print(acc,results,paired,checked)


if __name__=='__main__':
    main()
