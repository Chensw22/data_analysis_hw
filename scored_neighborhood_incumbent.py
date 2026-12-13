"""Replay 59789584, keeping unobserved training positions unavailable."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from scored_context_incumbent import verified_packet
from scored_partner_incumbent import load as proxy
from scored_category_incumbent import load as previous
from online_iteration_d11 import odds,replay
from kaggle_workflow import sha256
ROOT=Path(__file__).resolve().parent
NAME='proposal_d13_neighborhood'

def adjustments(ids,base,alternate=False):
    n=len(base)-4277
    delta=np.zeros(len(ids))
    hashes=json.loads((ROOT/'reports'/NAME/'selection.json').read_text())['sources']
    for kind in ('earth','zero'):
        path=ROOT/'experiments/support_d13'/f'{kind}.npz'
        assert sha256(path)==hashes[str(path.relative_to(ROOT))]
        with np.load(path) as a:
            np.testing.assert_array_equal(a['held_ids'],ids[:n])
            np.testing.assert_array_equal(a['ids'],ids[n:])
            delta[:n]+=odds(a['alternate' if alternate else 'held'])-odds(base[:n])
            delta[n:]+=(a['x']@a['beta'])*a['gate']
    return delta

def load():
    ids,y,base,k,l=previous()
    n=len(y)
    prior=proxy()
    np.testing.assert_array_equal(prior[0],ids)
    delta=adjustments(ids,prior[2])
    p=expit(odds(base)+delta)
    packet,csv=verified_packet(NAME,'prediction_packet.npz','59789584','0.83797')
    with np.load(packet) as a:
        np.testing.assert_array_equal(a['parent'],base[n:])
        np.testing.assert_array_equal(a['ids'],ids[n:])
        restored=replay(a)
    np.testing.assert_allclose(restored,p[n:],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(csv.PassengerId,ids[n:])
    np.testing.assert_array_equal(csv.Transported,p[n:]>=.5)
    p[n:]=restored
    np.testing.assert_array_equal(np.isfinite(p[:n]),k)
    assert k.sum()==1033 and ((p[:n][k]>=.5)==y[k]).sum()==847
    return ids,y,p,k,l

if __name__=='__main__':
    ids,y,p,k,l=load()
    print('59789584',len(p)-len(y),'test,',k.sum(),'held,',np.sum(~k),'unavailable')
