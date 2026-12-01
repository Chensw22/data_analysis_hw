"""Replay four archived methods only where their original decision parent still matches the incumbent."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from export_receipt_and_consensus_review_n30 import NAME as PARENT
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as HISTORY
from rebase_unscored_exports_d01 import OUT as REBASE
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_d01_rebased_booking_and_cabin_votes'
DIRECTION = 'proposal_n27_directional_foundation'
CABIN = 'proposal_n29_cabin_basket_concordance'
MEMBERS = {'proposal_n27_unanimous_party_experts':DIRECTION, 'proposal_n27_fifty_fare_adjudication':DIRECTION,
           'proposal_n30_unbilled_cabin_and_booking':CABIN, 'proposal_n30_routed_unbilled_solo_cabins':CABIN}


def replay(packet):
    current = packet['parent']
    base = current >= .5
    changes = ((packet['native']==base)&(packet['member']!=packet['native'])).any(0)
    return np.where(changes,np.where(current==.5,np.nextafter(.5,0),1-current),current)


def run():
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    test = pd.read_csv(ROOT/'data/raw/test.csv')
    np.testing.assert_array_equal(ids[n:],test.PassengerId)
    p,actual,digest = source(PARENT,test)
    np.testing.assert_array_equal(actual,b[n:])
    with np.load(HISTORY/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        region = a['uncovered']
    with np.load(REBASE/'votes.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['y'],y)
        votes = {name:row for name,row in zip(a['names'],a['votes'],strict=True)}
    files = {}
    def decisions(name):
        path = ART/name/'submission.csv'
        manifest = json.loads((ROOT/'reports'/name/'manifest.json').read_text())
        assert sha256(path)==manifest['sha256']
        df = pd.read_csv(path)
        np.testing.assert_array_equal(df.PassengerId,test.PassengerId)
        files[name] = manifest['sha256']
        return df.Transported.to_numpy(bool)
    members = np.stack([decisions(name) for name in MEMBERS])
    originals = np.stack([decisions(name) for name in MEMBERS.values()])
    for name,native in MEMBERS.items():
        meta = json.loads((ROOT/'reports'/name/'manifest.json').read_text())
        assert meta['parents'][native] == files[native]
    changed = (originals==actual)&(members!=originals)
    draws = []
    for tag in ('random','ordered'):
        v = np.stack([votes[mod+'/'+tag] for mod in MEMBERS])
        np.testing.assert_array_equal(v[:,n:],changed)
        draws.append(v)
    both = np.all(draws,axis=0)
    groups = np.array([i[:4] for i in ids[:n]])
    results = {}
    for tag,sets in zip(('random','ordered','same_module_both'),[*draws,both],strict=True):
        change = sets.any(0)
        gain = count(change[:n],known,b[:n]!=y)
        results[tag] = dict(all=gain,later=count(change[:n],later,b[:n]!=y),
          unresolved=count(change[:n],known&region[:n],b[:n]!=y),
          local_accuracy=np.mean((b[:n]^change[:n])[known]==y[known]),
          paired_orders=paired_order_uncertainty(groups,known,change[:n],b[:n]!=y))
        assert gain['fixed']>gain['harmed']
    out = ART/NAME
    out.mkdir(exist_ok=True)
    packet = dict(parent=p,ids=ids[n:],member=members,native=originals,member_names=np.array(list(MEMBERS)))
    model = out/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred = replay(packet)
    with np.load(model) as archived:
        restored = replay(archived)
    np.testing.assert_array_equal(pred,restored)
    np.testing.assert_array_equal((pred>=.5)!=actual,changed.any(0))
    csv = out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=restored)).to_csv(
        out/'test_probabilities.csv',index=False)
    checked = validate_submission(csv,ROOT/'data/raw/test.csv')
    for receipt in (ROOT/'reports').glob('*/online_attempts/*.json'):
        if receipt.parent.parent.name != NAME and json.loads(receipt.read_text()).get('file_sha256')==checked['sha256']:
            raise ValueError(f'Export already scored as {receipt}')
    changed_count = int(changed.any(0).sum())
    assert changed_count == 13
    version = NAME.removeprefix('proposal_')
    for folder in (out,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**checked,version=version,parents={PARENT:digest},training_rows=n,
                       changed=changed_count,frozen_inputs=files,model_sha256=sha256(model),reload_difference=0))
        write(folder/'selection.json',dict(version=version,validation=results,known_passengers=int(known.sum()),
              parent_accuracy=np.mean(b[:n][known]==y[known]),test_remaining=int((changed.any(0)&region[n:]).sum()),
              method='Exploratory selection after replay of 16 unscored archived exports. Apply each member '
                     'only where the historical reference prediction still equals the fifth champion. Local '
                     'protocols share historical passengers and use identical final test files.'))
    print(checked,changed_count,results,flush=True)


if __name__=='__main__':
    run()
