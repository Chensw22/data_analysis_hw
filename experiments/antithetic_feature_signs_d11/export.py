"""Freeze the original/mirrored native logit pair using the exact production formula."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from online_iteration_d11 import odds,replay,freeze
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/antithetic_feature_signs_d11'
REPORT=ROOT/'reports/antithetic_feature_signs_d11'

def load(tag):
    with np.load(ROOT/'artifacts/native_context_d11'/f'{tag}.npz') as z:
        q=z['q'];ids=z['ids'];parent=z['parent'];members=z['production_members'];old=z['old']
    reverse=np.full(len(q),np.nan);signals=np.full((8,len(q)),np.nan);seen=np.zeros(len(q),bool);seconds=0.;peak=0.
    hashes={}
    for c in range(6):
        path=OUT/f'{tag}_{c}.npz'
        with np.load(path) as z:
            pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q']);np.testing.assert_array_equal(ids[pos],z['ids'])
            assert not seen[pos].any();seen[pos]=True;reverse[pos]=z['p'];np.testing.assert_array_equal(z['old'],old[pos])
            if len(pos):
                signals[:,pos]=z['member_odds']
                assert tuple(z['views'])==(0,0,0,0,1,1,2,2)
            seconds+=float(z['seconds']);peak=max(peak,float(z['max_rss_mib']))
        hashes[str(path.relative_to(ROOT))]=sha256(path)
    assert seen.all() and np.isfinite(signals).all()
    np.testing.assert_allclose(expit(signals.mean(0)),reverse,atol=5e-6,rtol=0)
    paired=expit((odds(old)+odds(reverse))/2)
    packet=dict(ids=ids,parent=parent,old=old,new=paired,members=members,recipe='four_members',weight=.5)
    prediction=replay(packet)
    np.savez_compressed(OUT/f'{tag}.npz',**packet,q=q,reverse=reverse,member_odds=signals,p=prediction)
    return q,packet,prediction,dict(seconds=seconds,peak_rss_mib=peak,sources_sha256=hashes)

def compare(y,b,a):
    r=(a>=.5)==y;o=(b>=.5)==y
    loss=lambda p:float(-np.log(np.where(y,p,1-p).clip(1e-12)).mean())
    return dict(rows=len(y),correct_before=int(o.sum()),correct_after=int(r.sum()),fixed=int((r&~o).sum()),harmed=int((o&~r).sum()),net=int(r.sum()-o.sum()),before_log_loss=loss(b),after_log_loss=loss(a))

def main():
    q,full,p,resources=load('full')
    np.testing.assert_array_equal(q,np.arange(8693,12970))
    np.testing.assert_array_equal(full['ids'],pd.read_csv(ROOT/'data/official/test.csv').PassengerId)
    qh,held,ph,hr=load('fold4')
    y=pd.read_csv(ROOT/'data/official/train.csv').Transported.to_numpy(int)[qh]
    with np.load(OUT/'fold4.npz') as z:reverse=z['reverse']
    result=dict(method='For every original Causilo mixed-view member, negate all feature signs and keep the class encoding, input view, columns and 2048-row regional support fixed. Average original and negated ensemble logits equally. Apply half the paired-minus-original log-odds to each production terminal, retain the four-probability average and partner increment.',
                pilot=dict(native_reversed=compare(y,held['old'],reverse),native_paired=compare(y,held['old'],held['new']),production=compare(y,held['parent'],ph)),
                full=dict(rows=len(p),changed_best=int(np.sum((p>=.5)!=(full['parent']>=.5))),native_pair_changed_old=int(np.sum((full['new']>=.5)!=(full['old']>=.5)))),
                resources=dict(full=resources,pilot=hr),baseline_probe='reports/native_context_d11/probe.json',exploratory=True)
    with np.load(OUT/'full.npz') as z:
        restored=replay(z);np.testing.assert_array_equal(restored,p)
        np.testing.assert_array_equal(z['new'],expit((odds(z['old'])+odds(z['reverse']))/2))
    result['saved_replay_max_difference']=0.
    (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    freeze('antithetic_feature_signs',full,dict(method=result['method'],study='reports/antithetic_feature_signs_d11/results.json',
           pilot=result['pilot'],full=result['full'],source_sha256=sha256(OUT/'full.npz'),exploratory=True))
    print(json.dumps({k:v for k,v in result.items() if k!='resources'},indent=2))

if __name__=='__main__':main()
