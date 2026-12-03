"""Evaluate within-pair spending allocations relative to comparable training bookings."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load_four_member

ART = ROOT / "artifacts"
OUT = ART / "charge_allocation_d03"
REPORT = ROOT / "reports/charge_allocation_d03"
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CATEGORIES = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
ARMS = ["raw", "share", "global", "budget", "context"]
SETTINGS = dict(iterations=500, depth=6, learning_rate=.045, random_seed=441,
                loss_function="Logloss", verbose=False, thread_count=2, allow_writing_files=False)


def raw_features(frame):
    x = frame.drop(columns=["PassengerId", "Cabin"]).copy()
    x[["Deck", "CabinNumber", "Side"]] = frame.Cabin.str.split("/", expand=True)
    x.CabinNumber = pd.to_numeric(x.CabinNumber)
    groups = frame.PassengerId.str[:4]
    x["BookingSize"] = groups.map(groups.value_counts())
    x["TotalPaid"] = frame[FEES].sum(axis=1, min_count=5)
    for col in CATEGORIES:
        x[col] = x[col].fillna("?").astype(str)
    assert x.shape[1] == 15
    return x, groups.to_numpy(str)


def empirical(value, codes, train, pairs):
    """Count half of ties. For a training query remove every matching donor from its own booking."""
    left, den = np.zeros(len(value)), np.zeros(len(value))
    for cell in np.unique(codes):
        group = np.flatnonzero(codes == cell)
        pool = group[train[group]]
        a = np.sort(value[pool])
        left[group] = .5*(np.searchsorted(a, value[group]) + np.searchsorted(a, value[group], side="right"))
        den[group] = len(a)
    query, donor = pairs
    equal = codes[query] == codes[donor]
    dest, support = query[equal], donor[equal]
    credit = (value[support] < value[dest]).astype(float) + .5*(value[support] == value[dest])
    np.subtract.at(left, dest, credit)
    np.subtract.at(den, dest, 1.)
    assert (den >= 0).all() and (left >= 0).all() and (left <= den).all()
    return left, den


def features(x, groups, train, query):
    layout = np.r_[train, query]
    mask = np.arange(len(layout)) < len(train)
    frame = x.iloc[layout].reset_index(drop=True)
    amounts = frame[FEES].to_numpy(float)
    origin = pd.factorize(frame.HomePlanet,sort=True)[0]
    deck = pd.factorize(frame.Deck,sort=True)[0]
    age = np.digitize(frame.Age.fillna(-1), [0,13,20,40,65])
    blocks = {key:{} for key in ARMS[1:]}
    checks = []
    for i,j in combinations(range(5),2):
        observed = np.flatnonzero((amounts[:,i] > 0) & (amounts[:,j] > 0))
        ai, aj = amounts[observed,i], amounts[observed,j]
        value = ai/(ai+aj)
        eligible = mask[observed]
        assert eligible.any()
        order = groups[layout[observed]]
        # For every training row enumerate the typically 1-8 records of its own booking.
        sameq, samet = [], []
        for member in pd.Series(np.arange(len(observed))[eligible],index=order[eligible]).groupby(level=0):
            rows = member[1].to_numpy()
            sameq.extend(np.repeat(rows,len(rows))); samet.extend(np.tile(rows,len(rows)))
        pairs = np.asarray(sameq), np.asarray(samet)
        idx = np.floor(np.log2(ai+aj)).astype(int)
        globe = np.zeros(len(value),int)
        planet, floor, aged = origin[observed], deck[observed], age[observed]
        cell = idx*(origin.max()+1) + planet
        cabin = cell*(deck.max()+1) + floor
        all_keys = cabin*6 + aged
        key = f"{FEES[i]}_vs_{FEES[j]}"
        banks = {}
        prior = np.full(len(value),.5)
        levels=[globe,idx,cell,cabin,all_keys]
        for layer,codes in enumerate(levels):
            numerator,denominator = empirical(value,codes,eligible,pairs)
            strength = 2 if layer==0 else 24
            prior = (numerator + strength*prior)/(denominator + strength)
            if layer in (0,1,4):
                banks[{0:"global",1:"budget",4:"context"}[layer]] = prior
            if layer==4 and len(checks)<12:
                # Verify several ranks including one training row against a direct order-disjoint count.
                for row in [0,int(np.flatnonzero(eligible)[-1]),int(np.flatnonzero(~eligible)[0])]:
                    chosen=eligible & (codes==codes[row]) & (order!=order[row])
                    assert chosen.sum()==denominator[row]
                    assert ((value[chosen]<value[row]).sum()+.5*(value[chosen]==value[row]).sum())==numerator[row]
                    checks.append((key,row))
        for name,values in {"share":value,**banks}.items():
            block = np.full(len(layout),np.nan)
            block[observed]=values
            blocks[name][key]=block
    return frame, {key:pd.DataFrame(cols) for key,cols in blocks.items()}, len(checks)


def metric(y,b,a,mask):
    before = (b[mask]>=.5)==y[mask]
    after = (a[mask]>=.5)==y[mask]
    fixed,harmed=int((after & ~before).sum()), int((before & ~after).sum())
    return dict(rows=len(after),correct_before=int(before.sum()),correct_after=int(after.sum()),
                fixed=fixed,harmed=harmed,net=fixed-harmed)


def half(parent, challenger, reference):
    def odds(p):
        return logit(p.clip(1e-7,1-1e-7))
    return expit(odds(parent)+.5*(odds(challenger)-odds(reference)))


def run():
    ids,y,full_parent,known,later = load_four_member()
    parent = full_parent[:len(y)]
    raw=pd.concat([pd.read_csv(ROOT/"data/official"/f"{s}.csv",usecols=lambda c:c not in ("Name","Transported"))
                   for s in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(raw.PassengerId,ids)
    x,group=raw_features(raw)
    audit=pd.read_csv(ROOT/"reports/error_coverage_d02/passenger_coverage.csv.gz")
    np.testing.assert_array_equal(audit.PassengerId,ids[:len(y)][known])
    bank=np.flatnonzero(known)
    mixed=np.zeros(len(y),bool); mixed[bank]=audit.cohort.eq("mixed_spending")
    room=mixed & x.iloc[:len(y)][FEES].idxmax(axis=1).eq("RoomService").to_numpy()
    old_gap=np.zeros(len(y),bool); old_gap[bank]=audit.old_anchor_and_28_all_wrong
    all_wrong=np.zeros(len(y),bool); all_wrong[bank]=audit.all_wrong
    result=dict(reference=59260190,settings=SETTINGS,mode="Matched pair allocations in ten co-positive fee pairs.",
        main="Half context-minus-budget logit difference on the scored incumbent. Expand only if strictly positive on both pilot folds.",
        fold={},labels_reused=True)
    result["method"]=("Preserve all 15 raw fields for every arm. Four 25-column models add the same ten pairwise "
        "fields when both services have positive charges: raw within-pair share, its global CDF, its dyadic "
        "pair-budget CDF or a CDF additionally conditioned on origin then deck then age band. Each additional "
        "CDF level shrinks toward its parent with 24 observations. Every CDF uses only outer training data, "
        "with even the training passenger's own entire booking removed. Dyadic pair budget is fixed without labels.")
    OUT.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    scores=np.full((len(y),len(ARMS)),np.nan)
    for k in (4,0,1,2,3):
        with np.load(ART/f"dec02_three_action_repair_policy/reserved-raw-80971_{k}_references.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids)
            train=z["train"]; query=np.intersect1d(z["query"],bank)
            np.testing.assert_array_equal(y[train],z["y_train"])
            assert not np.intersect1d(group[train],group[query]).size
        path=OUT/f"fold{k}.npz"
        if path.exists():
            with np.load(path) as z:
                assert z["signature"].item()==signature
                np.testing.assert_array_equal(z["query"],query)
                np.testing.assert_array_equal(z["train"],train)
                scores[query]=z["p"]; checked=z["checked"].item()
        else:
            frame,blocks,checked=features(x,group,train,query)
            for j,arm in enumerate(ARMS):
                data=frame if arm=="raw" else pd.concat([frame,blocks[arm]],axis=1)
                assert data.shape[1]==(15 if arm=="raw" else 25)
                model=CatBoostClassifier(**SETTINGS).fit(data.iloc[:len(train)],y[train],cat_features=CATEGORIES)
                scores[query,j]=model.predict_proba(data.iloc[len(train):])[:,1]
                print(f"fold {k} completed {arm}",flush=True)
            assert np.isfinite(scores[query]).all()
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,train=train,query=query,ids=ids[query],p=scores[query],checked=checked,signature=signature)
            tmp.replace(path)
        rawp,sharep,globalp,budgetp,contextp=scores.T
        comparisons={"ctx_vs_raw":(rawp,contextp),"ctx_vs_global":(globalp,contextp),"ctx_vs_budget":(budgetp,contextp),
            "parent_with_ctx_minus_raw":(parent,half(parent,contextp,rawp)),
            "parent_with_ctx_minus_share":(parent,half(parent,contextp,sharep)),
            "parent_with_ctx_minus_global":(parent,half(parent,contextp,globalp)),
            "primary_ctx_minus_budget":(parent,half(parent,contextp,budgetp))}
        evaluated=np.isfinite(contextp)
        local=np.zeros(len(y),bool);local[query]=True
        result["fold"][k]={key:metric(y,b,p,local) for key,(b,p) in comparisons.items()}
        result["fold"][k]["verified_cdf_references"]=checked
        result["results"]={name:{key:metric(y,b,p,scope & evaluated) for key,(b,p) in comparisons.items()}
                           for name,scope in (("all",known),("later",later),("mixed",mixed),("room_leads_mixed",room),
                               ("historical_28_blind",old_gap),("historical_all_blind",all_wrong))}
        result["status"]="pilot" if k in (4,0) else "expanded"
        if k==0 and min(result["fold"][i]["primary_ctx_minus_budget"]["net"] for i in (4,0))<=0:
            result["status"]="stopped_after_pilot"
        elif k==3:
            result["status"]="complete"
        (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(k,result["fold"][k]["primary_ctx_minus_budget"],result["status"],flush=True)
        if result["status"]=="stopped_after_pilot":
            break


if __name__=="__main__":
    with threadpool_limits(2):
        run()
