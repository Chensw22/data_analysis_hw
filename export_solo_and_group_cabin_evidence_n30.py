"""Deploy the validated solo and multi-person booking rules on their disjoint populations."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT
from cabin_basket_champion_n29 import NAME as PARENT, source
from routed_unbilled_solo_cabins_n30 import NAME as SOLO, replay as solo_replay
from verify_unbilled_cabin_and_party_scope_n30 import NAME as PARTY, replay as party_replay
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n30_solo_and_group_cabin_evidence'


def component(packet,prefix):
    return {k[len(prefix):]:packet[k] for k in packet if k.startswith(prefix)}


def replay(packet):
    solo=component(packet,'solo_')
    party=component(packet,'party_')
    np.testing.assert_array_equal(solo['ids'],party['ids'])
    np.testing.assert_array_equal(solo['parent'],party['parent'])
    assert not (solo['eligible'] & ~party['solo']).any()
    return np.where(party['solo'],solo_replay(solo),party_replay(party))


def run():
    raw=pd.read_csv(ROOT/'data/raw/test.csv')
    _,parent,digest=source(PARENT,raw)
    packet={};metadata={};frozen={}
    for prefix,name,fn in [('solo',SOLO,solo_replay),('party',PARTY,party_replay)]:
        folder=ART/name
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['parents'][PARENT]==digest and manifest['model_sha256']==sha256(folder/'inputs.npz')
        inspected=validate_submission(folder/'submission.csv',ROOT/'data/raw/test.csv')
        assert inspected['sha256']==manifest['sha256']
        with np.load(folder/'inputs.npz') as z:
            np.testing.assert_array_equal(z['ids'],raw.PassengerId)
            np.testing.assert_array_equal(z['parent']>=.5,parent)
            frozen[prefix]=fn(z)>=.5
            np.testing.assert_array_equal(frozen[prefix],pd.read_csv(folder/'submission.csv').Transported)
            packet.update({prefix+'_'+key:z[key] for key in z.files})
        metadata[name]=manifest['model_sha256']
    model_solo=json.loads((ART/SOLO/'selection.json').read_text())
    assert int(packet['solo_minimum'])==model_solo['minimum']
    solo_row=model_solo['local']['operators'][str(model_solo['minimum'])]['all']
    model_party=json.loads((ART/PARTY/'selection.json').read_text())
    name=str(packet['party_chosen'])
    assert name==model_party['chosen']
    paired={}
    for tag,results in model_party['paired'].items():
        multi=results[name]['multi']
        paired[tag]=dict(solo=solo_row,multi=multi,combined={k:v+multi[k] for k,v in solo_row.items()})
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz'
    np.savez_compressed(model,**packet)
    forecast=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(forecast,again)
    hard=forecast>=.5;solo=packet['party_solo']
    np.testing.assert_array_equal(hard,np.where(solo,frozen['solo'],frozen['party']))
    edits=hard!=parent
    changed_by_party={'solo':int((edits&solo).sum()),'multi':int((edits&~solo).sum())}
    assert changed_by_party['solo']==model_solo['local']['operators'][str(model_solo['minimum'])]['test']
    assert changed_by_party['multi']==model_party['paired']['random'][name]['test_multi']
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=raw.PassengerId,Transported=hard)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=raw.PassengerId,probability=forecast,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(p.read_text()).get('file_sha256')==check['sha256'] for p in (ROOT/'reports').glob('*/online_attempts/*.json'))
    training_sizes = {json.loads((ART/k/'manifest.json').read_text())['training_rows'] for k in (SOLO, PARTY)}
    training_rows, = training_sizes
    version=NAME.removeprefix('proposal_')
    for folder in [out,ROOT/'reports'/NAME]:
        write(folder/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=training_rows,
            model_sha256=sha256(model),changed=int(edits.sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,mechanisms=metadata,paired=paired,changed_by_party=changed_by_party,
            scope='Use the two-of-three geography rule for solo orders and the party-corroborated geography rule for multi-person orders without a positive charge, retaining the same public parent. The strata are disjoint. The two combined counts share the same solo edits and validation passengers. Neither is a new holdout.'))
    print(paired,changed_by_party,check,flush=True)


if __name__=='__main__':run()
