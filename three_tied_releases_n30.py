"""Reproduce the third 82.534% release and expose the passengers all three releases predict alike."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT
from cabin_basket_champion_n29 import source
from remaining_shared_misses_after_panels_n29 import repeated_objections
from route_consensus_age_receipt_n30 import NAME, SEEDS, edit, replay
from tied_cabin_age_releases_n29 import data as previous


def data():
    f,y,g,ids,folds,conf,base,masks,solo,same=previous()
    n=len(y)
    receipt=json.loads((ROOT/'reports'/NAME/'followup_result.json').read_text())
    assert receipt['ref']=='59112114' and receipt['score']==.82534
    _,official,digest=source(NAME,f.iloc[n:])
    assert digest=='93e8ef67ba8e2bebc31f3b82cd13508bec3f8db5387a3eadfde5ed58da9ae541'
    model=ART/NAME/'inputs.npz'
    with np.load(model) as packet:
        np.testing.assert_array_equal(packet['ids'],ids[n:])
        np.testing.assert_array_equal(replay(packet)>=.5,official)
        minimum=int(packet['minimum'])
    core,_=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    eligible=core&f.Age.notna().to_numpy()[:n]
    votes=[]
    for tag in [*folds, *map(str,SEEDS)]:
        a=np.zeros((n,4));r=np.zeros((n,2,2))
        seen=np.zeros(n,bool)
        for k in range(8):
            if tag in folds:
                paths=[ART/'nov30_matched_age_response_surface'/f'{tag}_{k}.npz',
                       ART/'nov30_joint_receipt_kernel_density'/f'{tag}_{k}.npz']
                h=np.flatnonzero(folds[tag]==k)
                with np.load(paths[0]) as z,np.load(paths[1]) as v:
                    for packet in [z,v]:
                        np.testing.assert_array_equal(packet['ids'],ids[h])
                    a[h],r[h]=z['scores'],v['scores']
            else:
                path=ART/'nov30_consensus_age_receipt_replication'/f'{tag}_{k}.npz'
                with np.load(path) as z:
                    h=pd.Index(ids[:n]).get_indexer(z['ids'])
                    assert (h>=0).all()
                    a[h],r[h]=z['a'],z['r']
            assert not seen[h].any()
            seen[h]=True
        assert seen[eligible].all()
        votes.append(edit(a,r,base['random'][:n],conf[:n],eligible))
    delta=np.r_[np.stack(votes).sum(0)>=minimum,official!=base['random'][n:]]
    selection=json.loads((ROOT/'reports'/NAME/'selection.json').read_text())['results'][str(minimum)]
    assert selection['test']==int(delta[n:].sum())
    assert selection['all']['fixed']==int((delta[:n]&(base['random'][:n]!=y)).sum())
    assert selection['all']['harmed']==int((delta[:n]&(base['random'][:n]==y)).sum())
    for tag in folds:
        np.testing.assert_array_equal((base[tag]^delta)[n:],official)
    agreed={tag:matching&~delta for tag,matching in same.items()}
    assert all(a[n:].sum()==4263 for a in agreed.values())
    return f,y,g,ids,folds,conf,base,masks,solo,agreed


if __name__=='__main__':
    with threadpool_limits(1):
        f,y,_,ids,folds,conf,base,masks,_,agreed=data()
        n=len(y)
        print({t:{'train_agree':int((mask[:n]&masks[t]['all']).sum()),'test_agree':int(mask[n:].sum())} for t,mask in agreed.items()})
