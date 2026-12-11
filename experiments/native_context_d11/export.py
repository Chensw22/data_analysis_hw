"""Rebuild the fixed rank-view candidate and its fixed arithmetic-probability pooling contrast."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from online_iteration_d11 import freeze, replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_context_d11'
REPORT=ROOT/'reports/native_context_d11'

def packet(tag, probability_pool=False):
    with np.load(OUT/f'{tag}.npz') as z:
        q=z['q']
        native=z['p']
        values={k:z[k] for k in ('ids','parent','old')}
        values.update(recipe='four_members',weight=.5,members=z['production_members'])
    if probability_pool:
        members=np.full((8,len(q)),np.nan)
        seen=np.zeros(len(q),bool)
        for c in range(6):
            with np.load(OUT/f'{tag}_{c}.npz') as z:
                rows=z['q']
                pos=np.searchsorted(q,rows)
                np.testing.assert_array_equal(q[pos],rows)
                assert not seen[pos].any()
                if len(pos):members[:,pos]=z['member_odds']
                seen[pos]=True
        assert seen.all() and np.isfinite(members).all()
        np.testing.assert_allclose(expit(members.mean(axis=0)),native,atol=5e-6,rtol=0)
        native=expit(members.astype(float)).mean(axis=0)
    values['new']=native
    return values

def compare(y,before,after):
    b=(before>=.5)==y;a=(after>=.5)==y
    loss=lambda p:float(-np.log(np.where(y,p,1-p).clip(1e-12)).mean())
    return dict(rows=len(y),correct_before=int(b.sum()),correct_after=int(a.sum()),
                fixed=int((a&~b).sum()),harmed=int((b&~a).sum()),net=int(a.sum()-b.sum()),
                before_log_loss=loss(before),after_log_loss=loss(after))

def main():
    # The existing original export is only read and checked; its manifest remains frozen.
    original=packet('full')
    p=replay(original)
    source=ROOT/'artifacts/proposal_d11_rank_gaussian_context/prediction_packet.npz'
    with np.load(source) as z:
        np.testing.assert_array_equal(z['ids'],original['ids'])
        np.testing.assert_array_equal(replay(z),p)
        for key in ('parent','old','new','members','weight','recipe'):
            np.testing.assert_array_equal(z[key],original[key])
    old_manifest=ROOT/'reports/proposal_d11_rank_gaussian_context/manifest.json'
    manifest_before=sha256(old_manifest)
    revised=packet('full',True);new=replay(revised)
    held_old=packet('fold4');held_new=packet('fold4',True)
    with np.load(OUT/'fold4.npz') as z:q=z['q']
    truth=pd.read_csv(ROOT/'data/official/train.csv').Transported.to_numpy(int)[q]
    result=dict(method='Equal arithmetic mean of sigmoid of the eight native rank-Gaussian member log-odds. No fitted weights, temperatures or trimming. Compare against native mean-logit pooling; apply the fixed half native-versus-old-Causilo-eight log-odds change to every production terminal and retain the four-probability mean plus partner increment.',
                motivation='A single native view with extreme log odds can dominate logit averaging; probability averaging bounds each view contribution.',
                pilot=dict(native_vs_rank_logits=compare(truth,held_old['new'],held_new['new']),
                           native_vs_old_eight=compare(truth,held_old['old'],held_new['new']),
                           production_vs_best=compare(truth,held_new['parent'],replay(held_new)),
                           production_vs_rank_logits=compare(truth,replay(held_old),replay(held_new))),
                full=dict(rows=len(new),native_changed_vs_rank_logits=int(np.sum((revised['new']>=.5)!=(original['new']>=.5))),
                          production_changed_vs_best=int(np.sum((new>=.5)!=(revised['parent']>=.5))),
                          production_changed_vs_rank_logits=int(np.sum((new>=.5)!=(p>=.5)))),
                source_sha256={str(OUT/f'{tag}_{c}.npz'):sha256(OUT/f'{tag}_{c}.npz') for tag in ('fold4','full') for c in range(6)},
                original_export_replay_max_difference=0.,exploratory=True)
    result.update(duplicate_submission='proposal_d11_rank_gaussian_context' if np.array_equal(new>=.5,p>=.5) else None, submission_eligible=not np.array_equal(new>=.5,p>=.5))
    (REPORT/'probability_pool.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(OUT/'probability_pool_full.npz',**revised,probability=new)
    proposal=freeze('rank_probability_pool',revised,dict(method=result['method'],motivation=result['motivation'],
              study='reports/native_context_d11/probability_pool.json',pilot=result['pilot'],
              full=result['full'],source_sha256=sha256(OUT/'probability_pool_full.npz'),exploratory=True))
    assert sha256(old_manifest)==manifest_before
    print(json.dumps({'proposal':proposal,'pilot':result['pilot'],'full':result['full'],'original_manifest_unchanged':True},indent=2))

if __name__=='__main__':main()
