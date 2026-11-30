"""Combine separately replicated reviews of historical consensus and actual file disagreements."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from export_destination_and_zero_errors_n30 import NAME as PARENT
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_n30_receipt_and_consensus_review'


def replay(packet):
    changes = packet['consensus'] | packet['disputed']
    p = packet['parent']
    return np.where(changes, np.where(p == .5, np.nextafter(.5,0), 1-p), p)


def main():
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, parent, known, later = (a[k] for k in ('ids','y','reference','known','later'))
        quiet = a['historical_quiet']
        disagreement = a['release_disagreement']
    with np.load(ART / 'nov30_replicate_low_confidence_roster_vote/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['y'],y)
        consensus = (a['before'] & a['votes'].all(0)).any(0)
        np.testing.assert_array_equal(consensus, a['same_family_confirm'])
    with np.load(ART / 'nov30_audit_next_primary_candidate/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['parent'],parent)
        disputed = a['occurrence_control_real_disputes_both_reconfirm']
    assert not (consensus & ~quiet).any() and not (disputed & ~disagreement).any()
    assert not (consensus & disputed).any()
    flip = consensus | disputed
    n = len(y)
    wrong = y != parent[:n]
    def stats(mask):
        return dict(all=count(mask[:n],known,wrong),earlier=count(mask[:n],known & ~later,wrong),
                    later=count(mask[:n],later,wrong),test=int(mask[n:].sum()))
    rows = {k:stats(mask) for k,mask in dict(consensus=consensus,disputed=disputed,combined=flip).items()}
    result = rows['combined']
    assert result['all'] == dict(fixed=8,harmed=4) and result['test'] == 12
    test = pd.read_csv(ROOT / 'data/raw/test.csv')
    p, actual, digest = source(PARENT,test)
    np.testing.assert_array_equal(test.PassengerId.to_numpy(str), ids[n:])
    np.testing.assert_array_equal(actual, parent[n:])
    packet = dict(consensus=consensus[n:], disputed=disputed[n:], ids=ids[n:], parent=p)
    out = ART / NAME
    out.mkdir(exist_ok=True)
    model = out / 'inputs.npz'
    np.savez_compressed(model, **packet)
    prediction = replay(packet)
    with np.load(model) as a:
        reloaded = replay(a)
    np.testing.assert_array_equal(reloaded, prediction)
    np.testing.assert_array_equal((prediction >= .5) != actual, flip[n:])
    csv = out / 'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction >= .5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=reloaded)).to_csv(
        out / 'test_probabilities.csv',index=False)
    checked = validate_submission(csv,ROOT / 'data/raw/test.csv')
    for receipt in (ROOT / 'reports').glob('*/online_attempts/*.json'):
        if receipt.parent.parent.name != NAME and json.loads(receipt.read_text()).get('file_sha256') == checked['sha256']:
            raise ValueError(f'Already scored in {receipt}')
    version = NAME.removeprefix('proposal_')
    paired = paired_order_uncertainty(np.array([v[:4] for v in ids[:n]]),known,flip[:n],wrong)
    for folder in (out, ROOT / 'reports' / NAME):
        write(folder / 'selection.json',dict(version=version,results=rows,order_bootstrap=paired,
              method='For historical consensus with low proxy margin, require a repeated objection from the same '
              'model family in each additional allocation. For actual four-file disagreement, use the occurrence '
              'of purchased services only when the original vote and both additional full refits agree. '
              'Both independently evaluated rules are exploratory and use previously studied local outcomes.'))
        write(folder / 'manifest.json',dict(**checked,version=version,training_rows=n,changed=result['test'],
              parents={PARENT:digest},model_sha256=sha256(model),reload_difference=0))
    print(rows, paired, checked)


if __name__ == '__main__':
    main()
