"""Export the replicated real-cabin contrast across the entire four-file agreement region."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from export_destination_and_zero_errors_n30 import NAME as PARENT
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from replicate_spatial_partition_evidence_n30 import OUT as CABIN
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_n30_broad_cabin_placebo_check'


def proposals(votes):
    return (votes[:3].sum(0) >= 2) & votes[3:].any(0)


def replay(packet):
    p = packet['parent']
    flip = proposals(packet['votes'])
    return np.where(flip, np.where(p == .5, np.nextafter(.5, 0), 1 - p), p)


def run():
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, b, known, later = (a[k] for k in ('ids', 'y', 'reference', 'known', 'later'))
        common = a['historical_quiet'] | a['other_common']
    with np.load(CABIN / 'aligned.npz') as a:
        np.testing.assert_array_equal(ids, a['ids'])
        np.testing.assert_array_equal(y, a['y'])
        votes = a['votes'][:, 2]
    flip = proposals(votes)
    assert not (votes & ~common).any()
    n = len(y)
    wrong = y != b[:n]
    outcome = lambda mask: count(flip[:n], mask, wrong)
    result = dict(all=outcome(known), earlier=outcome(known & ~later), later=outcome(later),
                  test=int(flip[n:].sum()), individual_partitions=[count(s[:n], known, wrong) for s in votes],
                  order_bootstrap=paired_order_uncertainty(np.array([v[:4] for v in ids[:n]]), known, flip[:n], wrong))
    assert result['all'] == {'fixed':27, 'harmed':23} and result['test'] == 23
    test = pd.read_csv(ROOT / 'data/raw/test.csv')
    p, decisions, digest = source(PARENT, test)
    np.testing.assert_array_equal(b[n:], decisions)
    np.testing.assert_array_equal(test.PassengerId.to_numpy(str), ids[n:])
    out = ART / NAME
    out.mkdir(exist_ok=True)
    packet = dict(votes=votes[:, n:], parent=p, ids=ids[n:])
    model = out / 'inputs.npz'
    np.savez_compressed(model, **packet)
    prediction = replay(packet)
    with np.load(model) as archive:
        reloaded = replay(archive)
    np.testing.assert_array_equal(prediction, reloaded)
    np.testing.assert_array_equal((prediction >= .5) != decisions, flip[n:])
    csv = out / 'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=prediction >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=prediction, reload_probability=reloaded)).to_csv(
        out / 'test_probabilities.csv', index=False)
    checked = validate_submission(csv, ROOT / 'data/raw/test.csv')
    for receipt in (ROOT / 'reports').glob('*/online_attempts/*.json'):
        old = json.loads(receipt.read_text())
        if old.get('file_sha256') == checked['sha256'] and receipt.parent.parent.name != NAME:
            raise ValueError(f'File already submitted in {receipt}')
    version = NAME.removeprefix('proposal_')
    for folder in (out, ROOT / 'reports' / NAME):
        write(folder / 'manifest.json', dict(**checked, version=version, training_rows=n, changed=result['test'],
              parents={PARENT:digest}, model_sha256=sha256(model), reload_difference=0))
        write(folder / 'selection.json', dict(version=version, **result,
              selection='Historical exploratory choice. Real location must challenge the leader while the '
              'no-location and scrambled-position controls both support it. Require two of the first three '
              'booking allocations plus one of two further allocations. All fits reuse the same labelled data.'))
    print(result)


if __name__ == '__main__':
    run()
