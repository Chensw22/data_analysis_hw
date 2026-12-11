"""Evaluate joint outcome-free logical completion with a matched imputation-value control."""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.special import expit,logit
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from experiments.booking_surname_origin_d05.graph import graph,PLANETS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
OUT=ROOT/'artifacts/error_relations_d11';REPORT=ROOT/'reports/error_relations_d11'
FEES=['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck'];CATS=['HomePlanet','CryoSleep','Destination','VIP','Deck','Side']
SETTINGS=dict(iterations=450,depth=6,learning_rate=.04,l2_leaf_reg=5,loss_function='Logloss',random_seed=441,thread_count=1,allow_writing_files=False,verbose=False)

def build(ids):
 x,y,g,ii=load_manifest();np.testing.assert_array_equal(ii,ids)
 fixed=x.copy(); info={}
 # The graph sees only name, booking and observed origin; no outcome.
 data=graph();np.testing.assert_array_equal(data[0],ids)
 obs,home=data[5:7];mask=(obs<0)&(home>=0);fixed.loc[mask,'HomePlanet']=PLANETS[home[mask]]
 info['origin_graph']=int(mask.sum())
 path=ROOT/'artifacts/cabin_slot_matching_d04/joint_planet.csv'
 cabins=pd.read_csv(path).set_index('PassengerId').reindex(ids)
 for c in ['Deck','Side','CabinNumber']:
  vals=cabins[c].to_numpy();can=x[c].isna().to_numpy()&pd.notna(vals)
  if c=='CabinNumber':can &= pd.to_numeric(cabins[c]).to_numpy()>=0
  fixed.loc[can,c]=vals[can];info['cabin_'+c]=int(can.sum())
 paid=x[FEES].gt(0).any(axis=1)
 can=x.CryoSleep.isna()&paid;fixed.loc[can,'CryoSleep']='False';info['paid_awake']=int(can.sum())
 child=x.Age.le(12);sleep=x.CryoSleep.eq('True').fillna(False)
 for c in FEES:
  can=x[c].isna()&(child|sleep);fixed.loc[can,c]=0.;info['zero_'+c]=int(can.sum())
 can=x.VIP.isna()&(fixed.HomePlanet.eq('Earth')|x.Age.lt(18));fixed.loc[can,'VIP']='False';info['nonvip']=int(can.sum())
 # Preserve measured cells; TotalPaid is recomputed from its component observations.
 independent=[c for c in x if c not in ('TotalPaid','BookingSize')]
 for c in independent:
  keep=x[c].notna();np.testing.assert_array_equal(fixed.loc[keep,c],x.loc[keep,c])
 repaired={c:(x[c].isna()&fixed[c].notna()).to_numpy() for c in independent}
 changed=np.column_stack(list(repaired.values())).any(axis=1)
 sham=fixed.copy();rng=np.random.default_rng(20261211)
 for c,mask in repaired.items():
  q=np.flatnonzero(mask);sham.loc[q,c]=fixed[c].iloc[rng.permutation(q)].to_numpy()
 for frame in [fixed,sham]:frame['TotalPaid']=frame[FEES].sum(axis=1,min_count=5)
 # Identical original missingness flags in all arms, so recovering a value does not erase absence.
 tables=[x.copy(),fixed,sham]
 for frame in tables:
  for c in independent:frame[c+'_was_missing']=x[c].isna().astype(int)
  for c in CATS:frame[c]=frame[c].fillna('?').astype(str)
 info['repaired_train']=int(changed[:len(y)].sum());info['repaired_test']=int(changed[len(y):].sum())
 info['test_boundary_0p4_0p6']=None
 return tables,changed,info

def main():
 start=time.monotonic();ids,y,parent,known,late=load();n=len(y)
 frames,changed,info=build(ids)
 info['test_boundary_0p4_0p6']=int((changed[n:]&(abs(parent[n:]-.5)<.1)).sum())
 raw=pd.concat([pd.read_csv(ROOT/f'data/official/{p}.csv') for p in ['train','test']],ignore_index=True)
 missing=raw.drop(columns=['PassengerId','Transported','Name']).isna().any(axis=1).to_numpy()
 bad=(parent[:n]>=.5)!=y
 info['current_errors']={'total':int((bad&known).sum()),'complete_fields':int((bad&known&~missing[:n]).sum()),'missing_fields':int((bad&known&missing[:n]).sum())}
 protocol=dict(reference='59446939',hypothesis='Joint completion of true missing measurements, combining pre-existing name/booking origin graph and unique cabin constraints with positive-spend awake, child/sleeper zero spending, and Earth/minor non-VIP implications. No observed measurement is overwritten. Target labels enter only CatBoost training folds.',novelty='Combined completion package, including formerly omitted child/awake/VIP constraints, evaluated against current best with full-strength transfer. Individual planet/cabin and donor imputation directions were already studied; this is not a new discovery of those relations.',control='Independently permute recovered values only among rows originally missing that same field, preserving each imputed marginal and original missingness flags.',settings=SETTINGS,primary='Full-strength raw-trained versus repaired-trained log-odds change added to the best. Fixed half strength and query-only contrasts are diagnostics; no outcome-specific filtering.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 labels=['real_total','sham_total','real_query','sham_query','real_total_half']
 pred={k:np.full(len(ids),np.nan) for k in labels};native=np.full((3,len(ids)),np.nan)
 result={'protocol':protocol,'inventory':info,'folds':{}}
 odds=lambda p:logit(np.clip(p,1e-7,1-1e-7))
 for tag in ['fold4','fold0','fold1','fold2','fold3','full']:
  t,q=get_rows(tag);assert not np.intersect1d(ids[t].astype('U4'),ids[q].astype('U4')).size
  p=[];query=[]
  for j,frame in enumerate(frames):
   model=CatBoostClassifier(**SETTINGS);model.fit(frame.iloc[t],y[t],cat_features=CATS)
   pp=model.predict_proba(frame.iloc[q],thread_count=1)[:,1];p.append(pp)
   if j>0:query.append(model.predict_proba(frames[0].iloc[q],thread_count=1)[:,1])
   if tag=='full':
    path=OUT/f'full_{j}.cbm';model.save_model(str(path));back=CatBoostClassifier();back.load_model(str(path))
    np.testing.assert_array_equal(pp,back.predict_proba(frame.iloc[q],thread_count=1)[:,1])
  p=np.array(p);native[:,q]=p
  increments=[odds(p[1])-odds(p[0]),odds(p[2])-odds(p[0]),odds(p[1])-odds(query[0]),odds(p[2])-odds(query[1]),.5*(odds(p[1])-odds(p[0]))]
  for name,delta in zip(labels,increments):pred[name][q]=expit(odds(parent[q])+delta)
  np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,ids=ids[q],labels=y[t],native=p,query_raw=query,**{k:v[q] for k,v in pred.items()})
  if tag!='full':result['folds'][tag]={name:comparison(y[q],parent[q],pred[name][q]) for name in labels}
  else:result['test_changes']={name:int(((v[q]>=.5)!=(parent[q]>=.5)).sum()) for name,v in pred.items()}
  print(tag,{name:result['folds'][tag][name]['net'] for name in labels} if tag!='full' else result['test_changes'],flush=True)
 for scope,mask in [('overall',known),('later',late),('repaired',known&changed[:n]),('unrepaired',known&~changed[:n])]:
  result[scope]={name:comparison(y[mask],parent[:n][mask],v[:n][mask]) for name,v in pred.items()}
 result['native']={name:comparison(y[known],native[0,:n][known],native[j,:n][known]) for j,name in [(1,'real'),(2,'sham')]}
 result['seconds']=time.monotonic()-start
 np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,known=known,late=late,repaired=changed,native=native,**pred)
 (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 print('FINAL', {k:v['net'] for k,v in result['overall'].items()}, result['test_changes'], 'seconds',result['seconds'],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):main()
