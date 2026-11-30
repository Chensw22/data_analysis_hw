"""Freeze votes from matched bookings only after both new allocations confirm the result."""
import json

import numpy as np
import pandas as pd

from cabin_basket_champion_n29 import source
from export_destination_and_zero_errors_n30 import NAME as PARENT
from replicate_common_manifest_twins_n30 import ART, ROOT, OUT, REPORT, policies
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_n30_consensus_profile_twins'
RULE = 'original_plus_both'


def replay(packet):
    changes = policies(packet['votes'])[RULE]
    p = packet['parent']
    return np.where(changes, np.where(p == .5, np.nextafter(.5, 0), 1 - p), p)


def main():
    local = json.loads(REPORT.read_text())['results'][RULE]
    assert local['all'] == dict(fixed=34,harmed=23)
    for part in ('earlier','later'):
        assert local[part]['fixed'] > local[part]['harmed']
    with np.load(OUT / 'aligned.npz') as a:
        n = len(a['y'])
        ix = a['ids'][n:]
        votes = a['votes'][:, n:]
        decision = a['reference'][n:]
    test = pd.read_csv(ROOT / 'data/raw/test.csv')
    p, actual, digest = source(PARENT, test)
    np.testing.assert_array_equal(test.PassengerId.to_numpy(str), ix)
    np.testing.assert_array_equal(actual, decision)
    out = ART / NAME
    out.mkdir(exist_ok=True)
    model = out / 'inputs.npz'
    packet = dict(votes=votes, ids=ix, parent=p)
    np.savez_compressed(model, **packet)
    predicted = replay(packet)
    with np.load(model) as a:
        reloaded = replay(a)
    np.testing.assert_array_equal(reloaded, predicted)
    np.testing.assert_array_equal((reloaded >= .5) != actual, policies(votes)[RULE])
    assert ((predicted >= .5) != actual).sum() == local['test'] == 45
    csv = out / 'submission.csv'
    pd.DataFrame(dict(PassengerId=ix,Transported=predicted >= .5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ix,probability=predicted,reload_probability=reloaded)).to_csv(
        out / 'test_probabilities.csv',index=False)
    checked = validate_submission(csv, ROOT / 'data/raw/test.csv')
    for receipt in (ROOT / 'reports').glob('*/online_attempts/*.json'):
        if receipt.parent.parent.name != NAME and json.loads(receipt.read_text()).get('file_sha256') == checked['sha256']:
            raise ValueError(f'Duplicate of {receipt}')
    version = NAME.removeprefix('proposal_')
    for folder in (out, ROOT / 'reports' / NAME):
        write(folder / 'selection.json', dict(version=version, local=local, rule=RULE,
              method='Compare exact personal fields including all five bills, plus deck and side. Count each '
              'separate labelled booking once. At least two other bookings must exist. Select among three '
              'prespecified replication rules after inspection; the strict rule has positive earlier and '
              'later results. Apply to the entire four-file and nine-challenger unopposed region.'))
        write(folder / 'manifest.json', dict(**checked, version=version, training_rows=n, changed=local['test'],
              parents={PARENT:digest},model_sha256=sha256(model),reload_difference=0))
    print(local, checked)


if __name__ == '__main__':
    main()
