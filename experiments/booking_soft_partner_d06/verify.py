"""Recalculate every scored fold from the authenticated release and original predictions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,logit
from scored_partner_incumbent import load
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256


def main():
    report=ROOT/'reports/booking_soft_partner_d06'
    study=json.loads((report/'results.json').read_text())
    root,y0,members,_,_=load_members()
    center=members.mean(0)
    audit={}
    def log(x):
        return logit(np.clip(x,1e-7,1-1e-7))
    for prefix in ('fold','alt'):
        ids,y,current,mask,later=load(alternate=prefix=='alt')
        np.testing.assert_array_equal(root,ids)
        np.testing.assert_array_equal(y0,y)
        changes={k:np.full(len(y),np.nan) for k in ('real','sham','distance')}
        worst=0.
        for i in range(5):
            tag=prefix+str(i)
            t,q=get_rows(tag)
            stem=ROOT/'artifacts'
            soft=stem/'booking_soft_partner_d06'/f'{tag}.npz'
            assert sha256(soft)==study[prefix]['folds'][tag]['packet_sha256']
            with np.load(soft) as s,np.load(stem/'booking_party_matching_d06'/f'{tag}.npz') as h,np.load(stem/'catboost_cabin_graph_d06'/f'{tag}.npz') as r:
                ordinary=r['p'][r['arms'].tolist().index('raw')]
                original=references(tag,ids,y,center)['four_model'] if prefix=='alt' else center[q]
                expected=expit(log(original)+.25*(log(h['real'])-log(ordinary)))
                worst=max(worst,float(np.max(abs(expected-current[q]))))
                np.testing.assert_array_equal(current[q],expected)
                for data in (s,h,r):
                    np.testing.assert_array_equal(ids[q],data['ids'])
                    np.testing.assert_array_equal(np.sort(t),np.sort(data['t']))
                    assert not np.intersect1d(ids[t].astype('U4'),ids[q].astype('U4')).size
                for k in changes:
                    assert np.isnan(changes[k][q]).all()
                    changes[k][q]=expit(log(current[q])+.25*(log(s[k])-log(h[k])))
        result={}
        for sl,m in [('overall',mask),('later',later)]:
            truth=y[m]
            was=(current[:len(y)][m]>=.5)==truth
            for k,prob in changes.items():
                np.testing.assert_array_equal(np.isfinite(prob),mask)
                now=(prob[m]>=.5)==truth
                got=int((~was&now).sum()),int((was&~now).sum())
                expected=study[prefix][sl]['comparisons'][f'soft_{k}_vs_hard_{k}']['current']
                assert got==(expected['fixed'],expected['harmed'])
                result[sl+'_'+k]=list(got)
        audit[prefix]=dict(rows=int(mask.sum()),ref_max_absolute_error=worst,repairs_and_damage=result)
    (report/'reference_replay.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)

if __name__=='__main__':main()
