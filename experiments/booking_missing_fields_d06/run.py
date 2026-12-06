"""Test whether peers share missing fields in the official labelled roster."""
import os

for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name]="1"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"reports/booking_missing_fields_d06"
FILE=ROOT/"data/official/train.csv"
PARENT=ROOT/"artifacts/xtab_consensus_gate_d06/held.npz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hold(booking):
    key=("missing-field-66148/"+booking).encode()
    return int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),"big")%5==0


def compare(y,base,p):
    old,new=(base>=.5)==y,(p>=.5)==y
    return dict(rows=len(y),correct=int(new.sum()),accuracy=float(new.mean()),
                fixed=int((~old&new).sum()),lost=int((old&~new).sum()),net=int(new.sum()-old.sum()),
                log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),brier=float(np.mean((p-y)**2)))


def row_permutation(blocks,n,rng):
    mapping=np.arange(n)
    for v in blocks:
        mapping[v]=rng.permutation(v)
    return mapping


def split_test(booking,position,mask,seed):
    order=np.argsort(booking,kind="stable")
    unique,first,num=np.unique(booking[order],return_index=True,return_counts=True)
    inverse=np.searchsorted(unique,booking)
    size=num[inverse]
    cells=pd.DataFrame(dict(size=size,position=position,quarter=booking.astype(int)//2500))
    blocks=[v for v in cells.groupby(list(cells.columns),sort=True).indices.values() if len(v)>1]

    def totals(m):
        return np.add.reduceat(m[order],first,axis=0,dtype=np.int32)

    def shared_pairs(m):
        count=totals(m)
        return np.sum(count*(count-1)//2,axis=0)

    def peer(m):
        # Subtract the current passenger's mask from their observed booking totals.
        return (totals(m)[inverse]-m)/np.maximum(size[:,None]-1,1)

    observed=shared_pairs(mask)
    rng=np.random.default_rng(seed)
    dist=np.empty(999,dtype=int)
    for i in range(len(dist)):
        sim=mask[row_permutation(blocks,len(mask),rng)]
        dist[i]=shared_pairs(sim).sum()
    sham=mask[row_permutation(blocks,len(mask),np.random.default_rng(seed+100))]
    info=dict(passengers=len(mask),bookings=len(unique),with_peers=int((size>1).sum()),
              unordered_pairs=int(np.sum(num*(num-1)//2)),shared_fields=int(observed.sum()),
              shared_per_field=observed.tolist(),null_mean=float(dist.mean()),null_sd=float(dist.std(ddof=1)),
              null_95pct=np.percentile(dist,[2.5,97.5]).tolist(),p_upper=float((1+np.count_nonzero(dist>=observed.sum()))/1000))
    return info,peer(mask),peer(sham),size


def numeric_features(df,size,position,mask,fit):
    raw=df[["HomePlanet","Destination","CryoSleep","VIP"]].copy()
    cabin=df["Cabin"].str.split("/",expand=True)
    raw["deck"],raw["side"]=cabin[0],cabin[2]
    categories=raw.astype("string").fillna("missing")
    train_columns=pd.get_dummies(categories.loc[fit],dtype=float).columns
    dummy=pd.get_dummies(categories,dtype=float).reindex(columns=train_columns,fill_value=0)
    fees=["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
    return np.column_stack([dummy,df["Age"],np.log1p(df[fees]),pd.to_numeric(cabin[1]),size,position,mask])


def main():
    data=pd.read_csv(FILE,dtype={"PassengerId":"string"})
    ids=data.PassengerId.to_numpy(str)
    booking=data.PassengerId.str[:4].to_numpy(str)
    position=data.PassengerId.str[5:].astype(int).to_numpy()
    y=data.Transported.to_numpy(int)
    held=np.array([hold(v) for v in booking])
    fields=data.drop(columns=["PassengerId","Transported"])
    masks=fields.isna().to_numpy(dtype=np.uint8)
    risks={}; details={}
    real=np.zeros(masks.shape); sham=real.copy();size=np.zeros(len(y),int)
    assert len(set(booking[held])&set(booking[~held]))==0
    for offset,(name,split) in enumerate((("train",~held),("holdout",held))):
        details[name],real[split],sham[split],size[split]=split_test(booking[split],position[split],masks[split],66148+offset)
    base=numeric_features(data,size,position,masks,~held)
    for name,x in (("baseline",base),("real",np.column_stack((base,real))),("sham",np.column_stack((base,sham)))):
        model=HistGradientBoostingClassifier(max_iter=200,max_depth=5,learning_rate=.07,
                                             min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=66148)
        model.fit(x[~held],y[~held])
        risks[name]=model.predict_proba(x[held])[:,1]
    fit_results={name:compare(y[held],risks["baseline"],p) for name,p in risks.items()}
    with np.load(PARENT) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["y"],y)
        known=z["known"][held]
        center=z["parent"][held][known].astype(float)
        disagreement=z["eligible"][held][known]
    def odds(p):
        return logit(np.clip(p,1e-7,1-1e-7))
    transferred={"center":center}
    have_peer=size[held][known]>1
    y_known=y[held][known]
    for name in ("real","sham"):
        delta=.25*(odds(risks[name][known])-odds(risks["baseline"][known]))
        transferred[name]=np.where(have_peer,expit(odds(center)+delta),center)
    scored={key:{name:compare(y_known[idx],center[idx],p[idx]) for name,p in transferred.items()}
            for key,idx in (("all",np.ones(len(center),dtype=bool)),("with_peers",have_peer),
                            ("prior_xtab_consensus_disagreement_descriptive",disagreement))}
    s=scored["all"]
    advance=bool(details["train"]["shared_fields"]>details["train"]["null_mean"] and
                 details["holdout"]["p_upper"]<.05 and s["real"]["net"]>max(0,s["sham"]["net"]))
    summary=dict(fingerprint={str(p.relative_to(ROOT)):digest(p) for p in [FILE,PARENT,REPORT/"protocol.json",Path(__file__)]},
                 missing_fields=list(fields.columns),split=details,held_native=fit_results,held_transfers=scored,
                 qualified=advance,native_fit_interpretation="Raw own record and parsed cabin/booking size/position; Name enters as its missing flag only.")
    (REPORT/"results.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(dict(split=details,held_native=fit_results,transfers=s,qualified=advance),indent=1))


if __name__=="__main__":
    with threadpool_limits(1):main()
