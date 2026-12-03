"""Drop one original measurement from the entire training context for missing queries."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scored_context_incumbent import load_four_member
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import DESIGN, load_manifest

REPORT = ROOT/"reports/catboost_single_missing_d03"
OUT = ROOT/"artifacts/catboost_single_missing_d03"
FIELDS = ["HomePlanet","CryoSleep","Cabin","Destination","Age","VIP","RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
FEES = FIELDS[6:]
CATEGORIES = {"HomePlanet","CryoSleep","Destination","VIP","Deck","Side"}
SETTINGS = dict(iterations=450,depth=6,learning_rate=.04,l2_leaf_reg=5,loss_function="Logloss",random_seed=441,
                thread_count=2,allow_writing_files=False,verbose=False)


def fit(x,y,t):
    model = CatBoostClassifier(**SETTINGS)
    model.fit(x.iloc[t],y[t],cat_features=[c for c in x if c in CATEGORIES])
    return model


def paired_delta(parent,small,full):
    def odds(a):
        return logit(np.clip(a,1e-7,1-1e-7))
    return expit(odds(parent)+.5*(odds(small)-odds(full)))


def evaluate():
    x,y,g,ids = load_manifest()
    full_ids,labels,parent,known,later = load_four_member()
    np.testing.assert_array_equal(ids,full_ids)
    np.testing.assert_array_equal(y,labels)
    n=len(y)
    raw = pd.concat([pd.read_csv(ROOT/f"data/official/{part}.csv",usecols=["PassengerId",*FIELDS])
                     for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(raw.PassengerId,ids)
    assert x.shape[1] == 15
    for c in CATEGORIES:
        x[c]=x[c].fillna("__MISSING__").astype(str)
    missing=raw[FIELDS].isna().to_numpy()
    count=missing.sum(axis=1)
    natural=np.where(count==1,missing.argmax(axis=1),-1)
    with np.load(DESIGN/"design.npz") as design:
        np.testing.assert_array_equal(ids,design["ids"])
        fold,res=design["folds"][0,:n],design["reserved"][:n]
    REPORT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    report=dict(reference=59260190,raw_fields=FIELDS,settings=SETTINGS,folds={},
                masking="Exactly one of 11 original modeled fields; Name and PassengerId are not measurements in the 15-column model. Complete held-out rows are randomly permuted with a fixed seed and assigned once, in balanced field counts, to simulated masks.",
                calibrated_formula="logit(champion)+.5*(logit(drop-field model)-logit(native missing prediction)); applied only to naturally single-missing rows.",
                pilot="Later fold 4 and early fold 0 must both increase champion correct count to extend.",
                population={"single_missing_training":int((count[:n]==1).sum()),"single_missing_test":int((count[n:]==1).sum())})
    for k in [4,0,1,2,3]:
        t=np.flatnonzero(~res & (fold!=k))
        q=np.flatnonzero(known & (fold==k))
        assert not np.intersect1d(g[t],g[q]).size
        complete=q[count[q]==0]
        artificial=np.full(n,-1,int)
        assignment=np.random.default_rng(441+k).permutation(complete)
        artificial[assignment]=np.arange(len(assignment))%len(FIELDS)
        observed=q[count[q]==1]
        full=fit(x,y,t)
        native=np.full(n,np.nan)
        dropped=np.full(n,np.nan)
        synthetic_native=np.full(n,np.nan)
        synthetic_dropped=np.full(n,np.nan)
        native[observed]=full.predict_proba(x.iloc[observed])[:,1]
        by_field={}
        for j,field in enumerate(FIELDS):
            cols=["Deck","CabinNumber","Side"] if field=="Cabin" else [field]
            if field in FEES:
                cols.append("TotalPaid")
            reduced=x.drop(columns=cols)
            model=fit(reduced,y,t)
            a=q[natural[q]==j]
            b=q[artificial[q]==j]
            dropped[a]=model.predict_proba(reduced.iloc[a])[:,1]
            blank=x.iloc[b].copy()
            for c in cols:
                blank[c]="__MISSING__" if c in CATEGORIES else np.nan
            synthetic_native[b]=full.predict_proba(blank)[:,1]
            synthetic_dropped[b]=model.predict_proba(reduced.iloc[b])[:,1]
            by_field[field]={"natural":comparison(y[a],native[a],dropped[a]),
                             "simulated":comparison(y[b],synthetic_native[b],synthetic_dropped[b])}
        assert np.isfinite(np.r_[native[observed],dropped[observed],synthetic_native[complete],synthetic_dropped[complete]]).all()
        p=parent[:n].copy()
        p[observed]=paired_delta(parent[observed],dropped[observed],native[observed])
        result=dict(eligible=len(q),fields=by_field,natural=comparison(y[observed],native[observed],dropped[observed]),
                    simulated=comparison(y[complete],synthetic_native[complete],synthetic_dropped[complete]),
                    revised_natural=comparison(y[observed],parent[observed],p[observed]),
                    revised_full_fold=comparison(y[q],parent[q],p[q]))
        report["folds"][str(k)]=result
        np.savez_compressed(OUT/f"fold{k}.npz",query=ids[q],train=ids[t],natural_field=natural[q],masked_field=artificial[q],
                            native=native[q],dropped=dropped[q],masked_native=synthetic_native[q],
                            masked_dropped=synthetic_dropped[q],parent=parent[q],revised=p[q])
        if k==0:
            positive=all(v["revised_natural"]["net"]>0 for v in report["folds"].values())
            report["both_pilots_positive"]=positive
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,[(m,result[m]["rows"],result[m]["fixed"],result[m]["harmed"]) for m in ("natural","simulated","revised_natural")],flush=True)
        if k==0 and not positive:
            break


if __name__=="__main__":
    evaluate()
