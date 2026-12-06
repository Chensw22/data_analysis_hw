"""Check sampled edge plausibility and all frozen hard decisions independent of the experiment readout."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scored_partner_incumbent import load as strongest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.frozen_export_inventory_d06.audit import decisions
from kaggle_workflow import sha256
OUT=ROOT/'artifacts/partner_imputation_d06';REPORT=ROOT/'reports'/OUT.name
def rd(p):return json.loads(p.read_text())
def ratio(p):
    p=np.clip(p,1e-7,1-1e-7);return p/(1-p)

def investigate_edges():
    with np.load(OUT/'rosters.npz') as z,np.load(ROOT/'artifacts/booking_soft_partner_d06/marginals.npz') as m:
        edges=m['edges'];p=m['p'][m['modes'].tolist().index('real')];ids=z['booking']
        maps=np.concatenate([z['assignment'].reshape(8,-1),z['hard'][None]],axis=0)
        left=edges[:,0];right=edges[:,1]
        look=np.searchsorted(ids,left);n=len(np.unique(left))
        scores=[]
        for assignment in maps:
            chosen=assignment[look]==right
            assert chosen.sum()==n
            included=ids[assignment>=0]
            recovered=assignment[np.searchsorted(ids,assignment[np.searchsorted(ids,included)])]
            np.testing.assert_array_equal(recovered,included)
            scores.append(float(p[chosen].mean()))
        unique,counts=np.unique(left,return_counts=True)
        # Every matching contributes exactly one edge per left endpoint.
        target=float((p*p).sum()/n)
        baseline=float((p/np.repeat(counts,counts)).sum()/n) if np.all(left[:-1]<=left[1:]) else float(
                    (p/counts[np.searchsorted(unique,left)]).sum()/n)
        return {'mean_selected_edge_posterior':{'posterior_draws':scores[:4],'uniform_draws':scores[4:8],'hard':scores[8]},
                'theory_expected_posterior':target,'theory_uniform':baseline,'assigned_pairs_per_draw':n}

def main():
    outcome=rd(REPORT/'results.json');audit={'edges':investigate_edges()}
    for scope,prefix in (('historical','fold'),('alternate','alt')):
        ids,y,current,known,late=strongest(alternate=prefix=='alt')
        tot=np.zeros((2,2),int)
        draw_changes=np.zeros((4,2),int)
        for k in range(5):
            tag=f'{prefix}{k}'
            path=OUT/f'{tag}.npz';expected=outcome[scope]['folds'][tag]['packet']['sha256']
            assert sha256(path)==expected
            with np.load(path) as z:
                t,q=get_rows(tag)
                np.testing.assert_array_equal(z['t'],t[np.argsort(ids[t],kind='stable')])
                np.testing.assert_array_equal(z['q'],q);np.testing.assert_array_equal(z['ids'],ids[q])
                assert not set(ids[t].astype('U4')) & set(ids[q].astype('U4'))
                p=z['p']
                # Integrate each probability first, then multiply odds, independently of scipy.expit/logit.
                sums=np.add.reduce(p,axis=1)/4
                for i in (0,1):
                    odds=ratio(current[q])*np.power(ratio(sums[i])/ratio(sums[2]),.25)
                    reference=(current[q]>=.5)==y[q]
                    right=(odds>=1)==y[q];tot[i]+=[int((right&~reference).sum()),int((reference&~right).sum())]
                for j in range(4):
                    sums=np.subtract(np.add.reduce(p,axis=1),p[:,j])/3
                    for i in (0,1):
                        forecast=ratio(current[q])*np.power(ratio(sums[i])/ratio(sums[2]),.25)>=1.
                        draw_changes[j,i]+=int(((forecast==y[q]).sum())-reference.sum())
        for i,name in enumerate(('posterior_vs_hard','uniform_vs_hard')):
            score=outcome[scope]['overall']['pair'][name]['strong']
            assert tuple(tot[i])==(score['fixed'],score['harmed'])
        np.testing.assert_array_equal(draw_changes,outcome[scope]['overall']['omit_draw_net_posterior_and_uniform'])
        audit[scope]={'repairs_and_damage':tot.tolist(),'omit_one_draw_nets':draw_changes.tolist()}
    with np.load(OUT/'full_ensemble.npz') as z:
        q=np.arange(len(y),len(ids));np.testing.assert_array_equal(ids[q],z['ids'])
        dec=ratio(z['parent'])*np.power(ratio(z['posterior'])/ratio(z['hard']),.25)>=1.
        np.testing.assert_array_equal(dec,decisions(OUT/'full_replay.csv',ids[q]))
        with np.load(OUT/'full.npz') as native:
            p=native['p']
        baseline=z['parent']>=.5
        changes=[]
        for i in range(4):
            pp,_,ph=np.mean(p[:,np.arange(4)!=i],axis=1)
            revised=ratio(z['parent'])*np.power(ratio(pp)/ratio(ph),.25)>=1.
            changes.append(revised!=baseline)
        flags=np.stack(changes)
        audit['test_leave_one_draw_out']={'changed_counts':flags.sum(1).tolist(),
                                         'full_changes_repeated_in_all_four':int(((dec!=baseline)&flags.all(0)).sum()),
                                         'full_changes_repeated_in_each':(flags&(dec!=baseline)[None]).sum(1).tolist()}
    if outcome['eligible']:
        proposal=ROOT/'artifacts/proposal_rank_first_joint_partner_imputation/submission.csv'
        assert sha256(proposal)==sha256(OUT/'full_replay.csv')
    (REPORT/'review.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)
if __name__=='__main__':main()
