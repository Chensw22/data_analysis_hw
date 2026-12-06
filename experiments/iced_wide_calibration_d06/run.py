"""Out-of-booking residual calibration of 15-field class energies against a fixed four-field baseline."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.iced_density_d06.evaluate import OUT as DENSITY,REPORT as DREPORT,read,consensus
from experiments.xtab_d06.evaluate import metrics,paired
from kaggle_workflow import sha256

REPORT=ROOT/"reports/iced_wide_calibration_d06"
OUT=ROOT/"artifacts/iced_wide_calibration_d06"
TREE=ROOT/"artifacts/iced_tree_readout_d06"
ARMS=("reference","real","shuffled")


def odds(p):
    return logit(np.clip(p,1e-7,1-1e-7))


def inputs(tag,ids,y,center):
    packets=[]; provenance={}
    for sub in ("","manifest15"):
        art,rep=DENSITY/sub,DREPORT/sub
        q,p,_=read(tag,ids,y,art,rep)
        path=art/f"{tag}_calibrated.npz"
        with np.load(path) as z:
            layout={k:z[k] for k in ("q","t","s","cal","labels","shuffled")}
            pairs=z["energy"][:,len(layout["cal"]):].astype(float)
        assert pairs.shape==(2,len(q),2) and np.isfinite(pairs).all()
        if packets:
            for k,v in layout.items():np.testing.assert_array_equal(packets[0][0][k],v)
        packets.append((layout,p,pairs))
        provenance[str(path.relative_to(ROOT))]=sha256(path)
    narrow,wide=packets
    layout,p4,e4=narrow
    q=layout['q']
    tree_path=TREE/f"{tag}.npz"
    with np.load(tree_path) as z:
        for k in ("q","t","s","cal"):np.testing.assert_array_equal(z[k],layout[k])
        np.testing.assert_array_equal(z['ids'],ids[q])
        np.testing.assert_array_equal(z['training_labels'],y[layout['cal']])
        np.testing.assert_array_equal(z['energies'],sha256(DENSITY/f"{tag}_calibrated.npz"))
        np.testing.assert_array_equal(z['protocol'],sha256(ROOT/'reports/iced_tree_readout_d06/protocol.json'))
        cat=z['p'][0]
    provenance[str(tree_path.relative_to(ROOT))]=sha256(tree_path)
    narrow_logit=odds(p4[0])
    anchor=odds(center[q])
    shared=np.column_stack([anchor,odds(cat)-anchor,narrow_logit-anchor,e4[0].mean(1)])
    x={'reference':shared}
    for i,arm in enumerate(("real","shuffled")):
        prob=wide[1][i]
        shift=odds(prob)-narrow_logit
        disagreement=(prob>=.5)!=(center[q]>=.5)
        x[arm]=np.column_stack([shared,wide[2][i].mean(1),shift,shift*disagreement])
    return q,x,anchor,dict(cat=cat,iced4=p4[0],iced15=wide[1][0],iced15_shuffled=wide[1][1]),provenance


def fit_predict(x,offset,y,fit,ask):
    mu=x[fit].mean(0);sd=x[fit].std(0)
    sd=np.where(sd>1e-12,sd,1)
    full=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    matrix=full[fit];a=offset[fit];label=y[fit]
    def fun(beta):
        eta=a+matrix@beta
        loss=(np.logaddexp(0,eta)-label*eta).sum()+4*(beta@beta)
        grad=matrix.T@(expit(eta)-label)+8*beta
        return loss,grad
    model=minimize(fun,np.zeros(matrix.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-7,'maxiter':400})
    assert model.success, model.message
    beta=model.x
    return expit(offset[ask]+full[ask]@beta),dict(coef=beta.tolist(),mu=mu.tolist(),sd=sd.tolist(),fit_rows=len(fit),query_rows=len(ask))


def summarize(y,p):
    scores={k:metrics(y,v) for k,v in p.items()}
    compared={}
    for name,base in (("reference","center"),("real","reference"),("shuffled","reference"),("real","shuffled"),
                      ("transfer_real","center"),("transfer_shuffled","center"),("transfer_real","transfer_shuffled"),
                      ("iced15","iced4"),("iced15","cat")):
        pair=paired(y,p[name],p[base])
        pair['delta_log_loss']=scores[name]['log_loss']-scores[base]['log_loss']
        pair['delta_brier']=scores[name]['brier']-scores[base]['brier']
        compared[f"{name}_vs_{base}"]=pair
    return dict(rows=len(y),metrics=scores,pairs=compared)


def main():
    ids,y,members,known,later=load_members()
    center=members.mean(0)
    pilot1=json.loads((DREPORT/'results.json').read_text())['real']['table']['query_ids']
    pilot2=json.loads((DREPORT/'blocks/probe.json').read_text())['query_ids']
    assert len(pilot1)==128 and len(pilot2)==96
    probe=np.isin(ids[:len(y)],pilot1+pilot2)
    pilot_groups=np.unique(np.asarray(pilot1+pilot2).astype('U4'))
    booking=ids.astype('U4')
    pilot_book=np.isin(booking[:len(y)],pilot_groups)
    oof={n:np.full(len(y),np.nan) for n in (*ARMS,'cat','iced4','iced15','iced15_shuffled','transfer_real','transfer_shuffled')}
    outer=np.full(len(y),-1);inner=outer.copy(); models={}; provenance={}
    for k in range(5):
        tag=f"fold{k}"
        q,x,off,native,files=inputs(tag,ids,y,center)
        assert (outer[q]==-1).all()
        outer[q]=k
        provenance.update(files)
        for n,v in native.items():oof[n][q]=v
        models[tag]=[]
        for j,(tr,te) in enumerate(GroupKFold(3).split(q,groups=booking[q])):
            fit=tr[~pilot_book[q[tr]]]
            assert not np.intersect1d(booking[q[fit]],booking[q[te]]).size and not pilot_book[q[fit]].any()
            assert (inner[q[te]]==-1).all()
            inner[q[te]]=j
            entry=dict(fit_bookings=len(np.unique(booking[q[fit]])),query_bookings=len(np.unique(booking[q[te]])),models={})
            for name in ARMS:
                oof[name][q[te]],entry['models'][name]=fit_predict(x[name],off,y[q],fit,te)
            models[tag].append(entry)
        for n in ("real","shuffled"):
            d=.25*(odds(oof[n][q])-odds(oof['reference'][q]))
            oof[f'transfer_{n}'][q]=expit(off+d)
    np.testing.assert_array_equal(outer>=0,known)
    np.testing.assert_array_equal(inner>=0,known)
    np.testing.assert_array_equal(outer==4,later)
    for v in oof.values():np.testing.assert_array_equal(np.isfinite(v),known)
    oof['center']=center[:len(y)]
    rows=np.flatnonzero(known)
    votes,same=consensus(ids[rows])
    wrong=(votes!=y[rows])
    hist_wrong=np.zeros(len(y),bool);hist_right=hist_wrong.copy()
    hist_wrong[rows]=same&wrong;hist_right[rows]=same&~wrong
    assert hist_wrong.sum()==138 and hist_right.sum()==2681
    old_recovery=int(np.sum((oof['iced15'][hist_wrong]>=.5)==y[hist_wrong]))
    old_harm=int(np.sum((oof['iced15'][hist_right]>=.5)!=y[hist_right]))
    assert (old_recovery,old_harm)==(17,213)
    scope=dict(all=known,excluding_probes=known&~probe,excluding_probe_bookings=known&~pilot_book,late=later,
               prior_unanimous_wrong=hist_wrong,prior_unanimous_right=hist_right)
    scope.update({f'fold{k}':outer==k for k in range(5)})
    scores={n:summarize(y[mask],{k:v[mask] for k,v in oof.items()}) for n,mask in scope.items()}
    def qualifies(n):
        pair=scores[n]['pairs']
        return pair['transfer_real_vs_center']['net']>max(0,pair['transfer_shuffled_vs_center']['net'])
    mainpairs=scores['excluding_probe_bookings']['pairs']
    passed=(qualifies('all') and qualifies('excluding_probe_bookings') and
            scores['late']['pairs']['transfer_real_vs_center']['net']>=0 and
            mainpairs['real_vs_reference']['net']>0 and mainpairs['real_vs_reference']['delta_log_loss']<0 and
            mainpairs['real_vs_shuffled']['delta_log_loss']<0)
    proto=sha256(REPORT/'protocol.json')
    np.savez_compressed(OUT/'held.npz',ids=ids[:len(y)],y=y,known=known,outer=outer,inner=inner,
                        excluded_probe_bookings=pilot_book,protocol=proto,**oof)
    record=dict(members=MEMBERS,protocol_sha256=proto,inputs=provenance,measures=scores,
                original_probe_overlap=len(set(pilot1)&set(pilot2)),fold_calibrators=models,qualifies=bool(passed),
                prior_native_raw=dict(errors_with_a_new_correct_15_vote=old_recovery,correct_receiving_wrong_15_vote=old_harm))
    (REPORT/'results.json').write_text(json.dumps(record,indent=2)+'\n')
    for n in ('all','excluding_probe_bookings','late','prior_unanimous_wrong','prior_unanimous_right'):
        print(n, scores[n]['rows'],{k:(v['net'],round(v['delta_log_loss'],7)) for k,v in scores[n]['pairs'].items()
              if k in ('real_vs_reference','real_vs_shuffled','transfer_real_vs_center','transfer_shuffled_vs_center')})
    print('qualifies',passed)


if __name__=='__main__':
    with threadpool_limits(1):main()
