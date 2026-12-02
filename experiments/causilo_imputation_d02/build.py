"""Generate outcome-free multiple imputations and exact missing-pattern marginal controls."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from complete_joint_manifest_fields_d01 import FEES, donor_rows, manifest
from paired_view_interactions_n28 import matrices

OUT=ROOT/"artifacts/causilo_imputation_d02"
BANK=ROOT/"artifacts/dec02_three_action_repair_policy"
DRAWS=5


def build(folds,training,full=False):
    tables=[pd.read_csv(ROOT/"data/official"/f"{p}.csv",usecols=lambda c:c not in ("Name","Transported"))
            for p in ("train","test")]
    raw=pd.concat(tables,ignore_index=True)
    fields=raw.columns.drop("PassengerId")
    groups=raw.PassengerId.str[:4].to_numpy()
    peer=matrices(raw)[-1]
    if not full:
        with np.load(ROOT/"artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
            np.testing.assert_array_equal(z["ids"],raw.PassengerId)
            known=np.flatnonzero(z["known"])
    planet=raw.HomePlanet.groupby(groups)
    group_planet=planet.transform("first").where(planet.transform("nunique")==1)
    OUT.mkdir(exist_ok=True)
    for k in folds:
        if full:
            assert not training and k==0
            t=np.arange(len(tables[0]))
            q=np.arange(len(tables[0]),len(raw))
        else:
            with np.load(BANK/f"reserved-raw-80971_{k}_references.npz") as z:
                t=z["train"]
                q=t if training else np.intersect1d(z["query"],known)
        if not training:
            assert not np.intersect1d(groups[t],groups[q]).size
        rng=np.random.default_rng(67209+k+100*training)
        corrected=raw.copy()
        in_query=raw.index.isin(q)
        planet_missing=in_query&raw.HomePlanet.isna()&group_planet.notna()
        corrected.loc[planet_missing,"HomePlanet"]=group_planet[planet_missing]
        # Validate the leave-passenger-out planet shortcut on training orders.
        train_planets=raw.iloc[t][["HomePlanet"]].copy()
        train_planets["group"]=groups[t]
        check=[]
        for _,members in train_planets.groupby("group"):
            observed=members.HomePlanet.dropna().to_numpy()
            if len(observed)>1:
                for i in range(len(observed)):
                    others=np.unique(np.delete(observed,i))
                    if len(others)==1:
                        check.append(observed[i]==others[0])
        sleep_train=raw.iloc[t][raw.iloc[t].CryoSleep.eq(True)]
        counts={}
        for field in FEES:
            observed=sleep_train[field].dropna()
            proven=len(observed)>0 and observed.eq(0).all()
            eligible=in_query&raw.CryoSleep.eq(True)&raw[field].isna()
            if proven:
                corrected.loc[eligible,field]=0
            counts[field]={"observed_sleepers":len(observed),"positive":int(observed.gt(0).sum()),
                           "filled_zero":int(eligible.sum()) if proven else 0}
        original=raw.loc[q,fields].copy().reset_index(drop=True)
        initial=corrected.loc[q,fields].copy().reset_index(drop=True)
        numeric,_=manifest(corrected)
        absent=~np.isfinite(numeric[q])
        selections=np.full((len(q),DRAWS),-1,dtype=int)
        # For training completions each booking has donors from a disjoint half
        # of the fold's training orders, using only actually complete donors.
        halves=groups.astype(int)%2
        for h in (range(2) if training else range(1)):
            bank=t[(halves[t]!=h)&raw.iloc[t][fields].notna().all(axis=1).to_numpy()] if training else t
            target=(halves[q]==h) if training else np.ones(len(q),bool)
            for pattern in np.unique(absent[target],axis=0):
                if not pattern.any():
                    continue
                loc=np.flatnonzero(target&(absent==pattern).all(1))
                donors,_,weights=donor_rows(numeric,groups,peer,bank,q[loc],pattern,67209+k)
                # Stratify five draws through the fitted distance-weighted donor distribution.
                u=(np.arange(DRAWS)[None,:]/DRAWS+rng.uniform(size=(len(loc),1)))%1
                rank=(u[:,:,None] > weights.cumsum(1)[:,None,:]).sum(2).clip(0,weights.shape[1]-1)
                selections[loc]=np.take_along_axis(donors,rank,axis=1)
        orig_gaps=original.isna().to_numpy()
        original_patterns={tuple(p):np.flatnonzero((orig_gaps==p).all(1)) for p in np.unique(orig_gaps,axis=0) if p.any()}
        draws=[]
        for j in range(DRAWS):
            imputed=initial.copy()
            for f in fields:
                need=initial[f].isna().to_numpy()
                assert (selections[need,j]>=0).all()
                imputed.loc[need,f]=raw.iloc[selections[need,j]][f].to_numpy()
            assert not imputed.isna().any().any()
            control=imputed.copy()
            # Reassign whole vectors of imputed values within each original missingness pattern.
            # This exactly matches each complete-table arm's imputed marginal values.
            for pattern,rows in original_patterns.items():
                missing_fields=list(fields[np.asarray(pattern)])
                if len(rows)>1:
                    shuffled=rng.permutation(rows)
                    source=np.roll(shuffled,1)
                    control.loc[shuffled,missing_fields]=imputed.loc[source,missing_fields].to_numpy()
            for f in fields:
                observed=original[f].notna()
                np.testing.assert_array_equal(imputed.loc[observed,f],original.loc[observed,f])
                np.testing.assert_array_equal(control.loc[observed,f],original.loc[observed,f])
                np.testing.assert_array_equal(np.sort(imputed.loc[~observed,f]),np.sort(control.loc[~observed,f]))
            draws.append((imputed,control))
        info={"rows":len(q),"missing":int(orig_gaps.any(1).sum()),"complete":int((~orig_gaps.any(1)).sum()),
              "sleep_rule":counts,"planet_consensus_correct":int(np.sum(check)),"planet_consensus_observed":len(check),
              "planet_fills":int(planet_missing.sum()),"donor_rows_train_only":True,"draws":DRAWS}
        role="train_design" if training else "design"
        design_name="full_test_design.pkl" if full else f"fold{k}_{role}.pkl"
        with (OUT/design_name).open("wb") as fp:
            pickle.dump((q,t,raw.PassengerId.iloc[q].to_numpy(str),original,draws,info),fp)
        print(k,json.dumps(info),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--folds",type=int,nargs="+",default=[4,0])
    parser.add_argument("--training",action="store_true")
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    build([0] if args.full else args.folds,args.training,args.full)
