"""One fixed bounded-Brier CatBoost fit with positive Gauss-Newton curvature."""
from pathlib import Path
import sys,json,time,resource,math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from catboost import CatBoostRegressor,Pool
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features
from experiments.catboost_single_missing_d03.run import SETTINGS,CATEGORIES
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from scored_context_incumbent import verified_packet
from kaggle_workflow import sha256
from online_iteration_d11 import freeze,replay
OUT=ROOT/'artifacts/brier_newton_d11';REPORT=ROOT/'reports/brier_newton_d11'
TRANSFER=.5
PARAMS=SETTINGS|dict(eval_metric='Logloss',thread_count=1,leaf_estimation_method='Newton',leaf_estimation_iterations=1,boost_from_average=False)

class BrierGaussNewton:
 def calc_ders_range(self,approxes,targets,weights):
  result=[]
  for i in range(len(approxes)):
   a=approxes[i]
   if a>=0:p=1.0/(1.0+math.exp(-a))
   else:
    e=math.exp(a);p=e/(1.0+e)
   variance=p*(1.0-p)
   first=-2.0*(p-targets[i])*variance
   # Negative Gauss-Newton curvature, not the exact negative Hessian.
   second=-2.0*variance*variance
   if weights is not None:first*=weights[i];second*=weights[i]
   result.append((first,second))
  return result

def derivative_check():
 a=np.array([-6.,-3.,-1.,0.,1.,3.,6.]);eps=1e-4;errors=[]
 for target in [0.,1.]:
  y=np.full(len(a),target);reported=-np.asarray(BrierGaussNewton().calc_ders_range(a,y,None))
  loss=lambda z:(expit(z)-target)**2
  first=(loss(a+eps)-loss(a-eps))/(2*eps)
  np.testing.assert_allclose(reported[:,0],first,atol=1e-8,rtol=1e-6)
  jacobian=(expit(a+eps)-expit(a-eps))/(2*eps)
  np.testing.assert_allclose(reported[:,1],2*jacobian**2,atol=1e-8,rtol=1e-6)
  errors.append([float(np.max(abs(reported[:,0]-first))),float(np.max(abs(reported[:,1]-2*jacobian**2)))])
 return dict(scores=a.tolist(),targets=[0,1],epsilon=eps,max_gradient_and_gauss_newton_errors=errors,curvature='2*(dp/da)^2; a positive Gauss-Newton approximation, deliberately not the true Hessian.')

def main():
 start=time.monotonic();check=derivative_check()
 ids,y,parent,known,late=load();n=len(y)
 frame,truth,groups,order=build_features();np.testing.assert_array_equal(order,ids);np.testing.assert_array_equal(truth,y)
 cats=[c for c in frame if c in CATEGORIES];assert frame.shape[1]==25
 source,_=verified_packet('proposal_rank_first_cross_booking_partner_features','prediction_packet.npz','59446939','0.83633')
 settings=PARAMS|dict(loss_function='custom sigmoid Brier with Gauss-Newton curvature')
 protocol=dict(reference='59446939',hypothesis='Use positive Gauss-Newton curvature to advance bounded Brier optimization under the fixed training budget. Earlier Gradient recipe remains an intact underoptimized result, not evidence against the objective family.',settings=settings,objective='p=sigmoid(a); L=(p-y)^2; exact negative gradient=-2*(p-y)*p*(1-p); negative approximate curvature=-2*[p*(1-p)]^2.',solver='Newton leaf estimation, one iteration; uses positive Gauss-Newton approximation, not the exact Hessian of this nonconvex loss.',fields=list(frame),categorical=cats,derivative_check=check,release='Full fit first, one pre-existing fold4 diagnostic, fixed half log-odds difference against the production same-feature Logloss model. No parameter search.',source_sha256=sha256(Path(__file__)),feature_source_sha256=sha256(ROOT/'experiments/lq_partner_loss_d11/run.py'),production_packet_sha256=sha256(source),gradient_study_sha256=sha256(ROOT/'reports/brier_partner_loss_d11/results.json'))
 (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 result={'protocol':protocol,'parts':{}};packet=None
 for tag in ['full','fold4']:
  t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
  assert not np.intersect1d(groups[t],groups[q]).size
  train=Pool(frame.iloc[t],y[t].astype(float),cat_features=cats,group_id=groups[t],thread_count=1)
  model=CatBoostRegressor(**(PARAMS|dict(loss_function=BrierGaussNewton())))
  model.fit(train)
  score=model.predict(frame.iloc[q],prediction_type='RawFormulaVal',thread_count=1);p=expit(score)
  train_probability=expit(model.predict(frame.iloc[t],prediction_type='RawFormulaVal',thread_count=1))
  path=OUT/f'{tag}.cbm';model.save_model(str(path));back=CatBoostRegressor();back.load_model(str(path))
  np.testing.assert_array_equal(score,back.predict(frame.iloc[q],prediction_type='RawFormulaVal',thread_count=1))
  previous=CatBoostRegressor();previous.load_model(str(ROOT/f'artifacts/brier_partner_loss_d11/{tag}.cbm'))
  gradient_train=expit(previous.predict(frame.iloc[t],prediction_type='RawFormulaVal',thread_count=1))
  if tag=='full':
   with np.load(source) as z:np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new']
  else:
   with np.load(ROOT/f'artifacts/booking_party_matching_d06/{tag}.npz') as z:
    np.testing.assert_array_equal(z['ids'],ids[q]);np.testing.assert_array_equal(z['labels'],y[z['t']]);np.testing.assert_array_equal(z['t'],t);old=z['real']
  data=dict(ids=ids[q],parent=parent[q],old=old,new=p,weight=TRANSFER,recipe='increment');revised=replay(data)
  np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,training_labels=y[t],training_probability=train_probability,gradient_training_probability=gradient_train,raw_score=score,probability=p,revised=revised,**data)
  info=dict(rows=len(q),train_rows=len(t),native_probability_range=[float(p.min()),float(p.max())],probability_out_of_bounds=int(((p<0)|(p>1)).sum()),model_sha256=sha256(path),prediction_sha256=sha256(OUT/f'{tag}.npz'),reload_max_error=0.,training={'gauss_newton':dict(probability_range=[float(train_probability.min()),float(train_probability.max())],brier=float(np.mean((train_probability-y[t])**2)),correct=int(((train_probability>=.5)==y[t]).sum())),'gradient':dict(probability_range=[float(gradient_train.min()),float(gradient_train.max())],brier=float(np.mean((gradient_train-y[t])**2)),correct=int(((gradient_train>=.5)==y[t]).sum()))})
  if tag=='fold4':
   info['native_vs_same_feature_logloss']=comparison(y[q],old,p)
   info['transferred_vs_best']=comparison(y[q],parent[q],revised)
   info['native_brier']={'logloss_model':float(np.mean((old-y[q])**2)),'brier_model':float(np.mean((p-y[q])**2))}
   with np.load(ROOT/f'artifacts/brier_partner_loss_d11/{tag}.npz') as z:info['native_vs_gradient']=comparison(y[q],z['probability'],p)
  else:
   packet=data;info['native_changes_vs_best']=int(((p>=.5)!=(parent[q]>=.5)).sum());info['transfer_changes_vs_best']=int(((revised>=.5)!=(parent[q]>=.5)).sum())
  result['parts'][tag]=info;print(tag,info,flush=True)
 result['seconds']=time.monotonic()-start;result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
 evidence=dict(method='Native bounded sigmoid-Brier CatBoost using positive Gauss-Newton approximate curvature; fixed half logit increment versus the same-feature Logloss model.',study='reports/brier_newton_d11/results.json',protocol_sha256=sha256(REPORT/'protocol.json'),full=result['parts']['full'],held_fold4=result['parts']['fold4'],exploratory=True)
 result['proposal']=freeze('brier_newton',packet,evidence)
 (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 print('COMPLETE',result['proposal'],result['seconds'],result['peak_rss_mib'],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):main()
