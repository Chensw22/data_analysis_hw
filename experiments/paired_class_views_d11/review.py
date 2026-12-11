"""Check existing exact binary-encoding reversals before any repeated Causilo fitting."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,logit
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from scored_partner_incumbent import load
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256

A=ROOT/'artifacts';R=ROOT/'reports/paired_class_views_d11'
odds=lambda p:logit(np.clip(p,1e-7,1-1e-7))
ids,y,best,known,late=load();ii,yy,members,kk,ll=load_members()
np.testing.assert_array_equal(ids,ii);np.testing.assert_array_equal(y,yy)
parts={k:[] for k in ('q','old','reverse')};report={}
for k in range(5):
 path=A/'causilo_regional_label_pair_d04'/f'fold{k}_aggregate.npz'
 with np.load(path) as z:
  q=z['query'];np.testing.assert_array_equal(z['ids'],ids[q]);old,rev=z['forward'],z['reverse']
 prob=(old+rev)/2;paired=expit((odds(old)+odds(rev))/2)
 def move(new):
  delta=.5*(odds(new)-odds(old));center=expit(odds(members[:,q])+delta).mean(0)
  return expit(odds(center)+odds(best[q])-odds(members[:,q].mean(0)))
 p,pp=move(paired),move(prob)
 report[f'fold{k}']=dict(native_logit=comparison(y[q],old,paired),native_changed_vs_prob=int(np.sum((prob>=.5)!=(paired>=.5))),
                        production_logit=comparison(y[q],best[q],p),production_probability=comparison(y[q],best[q],pp),
                        production_changed_vs_prob=int(np.sum((p>=.5)!=(pp>=.5))))
 for key,value in zip(parts,(q,old,rev),strict=True):parts[key].append(value)
q,old,rev=[np.concatenate(parts[k]) for k in parts];ix=np.argsort(q);q,old,rev=q[ix],old[ix],rev[ix]
paired=expit((odds(old)+odds(rev))/2);prob=(old+rev)/2
np.testing.assert_array_equal(q,np.flatnonzero(known))
def move(new):
 delta=.5*(odds(new)-odds(old));center=expit(odds(members[:,q])+delta).mean(0)
 return expit(odds(center)+odds(best[q])-odds(members[:,q].mean(0)))
p,pp=move(paired),move(prob)
report['overall']=dict(native_logit=comparison(y[q],old,paired),production_logit=comparison(y[q],best[q],p),
 production_probability=comparison(y[q],best[q],pp),native_changed_vs_prob=int(np.sum((paired>=.5)!=(prob>=.5))),
 production_changed_vs_prob=int(np.sum((p>=.5)!=(pp>=.5))))
report['finding']='The eight-sign class reversal is mathematically identical to the existing fit-on-1-y/take-class0 experiment. Only the final two-ensemble logit pooling differs from the existing probability pooling.'
report['native_source']='experiments/causilo_regional_label_pair_d04/worker.py'
report['native_source_sha256']=sha256(ROOT/report['native_source'])
report['new_native_training']=False
report['full_cache_available']=False
(R/'review.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(A/'paired_class_views_d11/held.npz',q=q,ids=ids[q],y=y[q],old=old,reverse=rev,paired=paired,probability_mean=prob,parent=best[q],production=p,probability_production=pp)
print(json.dumps(report,indent=2))
