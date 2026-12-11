"""One fixed native Lq binary-regression fit on the production partner feature table."""
from pathlib import Path
import sys,json,time,resource
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.special import expit,logit
from catboost import CatBoostRegressor,Pool
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.catboost_single_missing_d03.run import SETTINGS,CATEGORIES
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from scored_context_incumbent import verified_packet
from kaggle_workflow import sha256
from online_iteration_d11 import freeze,replay
OUT=ROOT/'artifacts/lq_partner_loss_d11';REPORT=ROOT/'reports/lq_partner_loss_d11'
Q=1.5;TRANSFER=.5;CLIP=1e-7
PARAMS=SETTINGS|dict(loss_function='Lq:q=1.5',eval_metric='RMSE',thread_count=1,leaf_estimation_method='Gradient',leaf_estimation_iterations=1)

def probability(raw):
 s=np.clip(np.asarray(raw,float),CLIP,1-CLIP)
 return np.sqrt(s)/(np.sqrt(s)+np.sqrt(1-s))

def build_features():
 raw,extra,y,groups,ids=features()
 return pd.concat([raw,extra],axis=1),y,groups,ids

def main():
 start=time.monotonic();ids,y,parent,known,late=load();n=len(y)
 frame,truth,groups,order=build_features();np.testing.assert_array_equal(order,ids);np.testing.assert_array_equal(truth,y)
 cats=[c for c in frame if c in CATEGORIES];assert frame.shape[1]==25
 observed=pd.read_csv(ROOT/'data/official/train.csv').drop(columns=['PassengerId','Name','Transported']).notna().all(axis=1).to_numpy()
 source,_=verified_packet('proposal_rank_first_cross_booking_partner_features','prediction_packet.npz','59446939','0.83633')
 protocol=dict(reference='59446939',hypothesis='Fit the complete original 25-feature transport task under Lq with q=1.5, changing native training behavior on complete records. This does not assume any labels are erroneous.',novelty='Existing label smoothing used CrossEntropy and focal gamma2 was applied to Mitra; repository search found no native transport CatBoost Lq fit. This is a new fit from raw outcomes, not a learned combination of archived probabilities.',settings=PARAMS,fields=list(frame),categorical=cats,inverse_link='p=sqrt(s)/(sqrt(s)+sqrt(1-s)); s=clip(regression_output,1e-7,1-1e-7). This is the population optimum inverse link for binary targets and q=1.5.',comparison='Lq uses its native Gradient leaf solver; the established same-feature Logloss control used its native Newton solver. Thus the implemented objective/solver pair changes, not merely a probability link.',release='Full fit first, then one existing fold4 diagnostic. Fixed 0.5 log-odds change against the production same-feature Logloss tree, added to the original best. Do not select weight/threshold from this diagnostic.',source_sha256=sha256(Path(__file__)),production_packet_sha256=sha256(source),pair_links_sha256=sha256(ROOT/'artifacts/booking_party_matching_d06/pairs.npz'))
 (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 result={'protocol':protocol,'parts':{}};packet=None
 for tag in ['full','fold4']:
  t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
  assert not np.intersect1d(groups[t],groups[q]).size
  train=Pool(frame.iloc[t],y[t].astype(float),cat_features=cats,group_id=groups[t],thread_count=1)
  model=CatBoostRegressor(**PARAMS);model.fit(train)
  reg=model.predict(frame.iloc[q],thread_count=1);p=probability(reg)
  path=OUT/f'{tag}.cbm';model.save_model(str(path));restored=CatBoostRegressor();restored.load_model(str(path))
  back=restored.predict(frame.iloc[q],thread_count=1);np.testing.assert_array_equal(reg,back)
  if tag=='full':
   with np.load(source) as z:
    np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new']
  else:
   with np.load(ROOT/f'artifacts/booking_party_matching_d06/{tag}.npz') as z:
    np.testing.assert_array_equal(z['ids'],ids[q]);np.testing.assert_array_equal(z['labels'],y[z['t']]);np.testing.assert_array_equal(z['t'],t);old=z['real']
  data=dict(ids=ids[q],parent=parent[q],old=old,new=p,weight=TRANSFER,recipe='increment')
  revised=replay(data)
  np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,training_labels=y[t],regression=reg,probability=p,revised=revised,**data)
  info=dict(rows=len(q),train_rows=len(t),below_zero=int((reg<0).sum()),above_one=int((reg>1).sum()),clipped_rows=int(((reg<CLIP)|(reg>1-CLIP)).sum()),regression_range=[float(reg.min()),float(reg.max())],model_sha256=sha256(path),prediction_sha256=sha256(OUT/f'{tag}.npz'),reload_max_error=0.)
  if tag=='fold4':
   info['native_vs_same_feature_logloss']=comparison(y[q],old,p)
   info['transferred_vs_best']=comparison(y[q],parent[q],revised)
   complete=observed[q]
   info['complete_records_transfer']=comparison(y[q][complete],parent[q][complete],revised[complete])
  else:
   packet=data;info['native_changes_vs_best']=int(((p>=.5)!=(parent[q]>=.5)).sum());info['transfer_changes_vs_best']=int(((revised>=.5)!=(parent[q]>=.5)).sum())
  result['parts'][tag]=info;print(tag,info,flush=True)
 result['seconds']=time.monotonic()-start;result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
 evidence=dict(method='Native q=1.5 Lq CatBoost binary regression on the fixed 25 partner fields; fixed half logit increment versus same-feature Logloss.',study='reports/lq_partner_loss_d11/results.json',protocol_sha256=sha256(REPORT/'protocol.json'),full=result['parts']['full'],held_fold4=result['parts']['fold4'],clip=CLIP,exploratory=True)
 result['proposal']=freeze('lq_partner_loss',packet,evidence)
 (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 print('COMPLETE',result['proposal'],result['seconds'],result['peak_rss_mib'],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):main()
