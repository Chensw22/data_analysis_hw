"""Observable cohort dictionary and early-only cross-fitted ranking by changed correct decisions."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import logit

FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def dictionary(raw):
    g = raw.PassengerId.str[:4]
    age, f = raw.Age, raw[FEES]
    known = f.notna().all(axis=1)
    home = raw.HomePlanet.fillna("?")
    sleep = raw.CryoSleep
    # Missing peers remain distinguishable from a truly observed identical state.
    paid = f.gt(0).any(axis=1)
    size = g.map(g.value_counts())
    total = f.sum(axis=1,min_count=5)
    spenders = paid.groupby(g).transform("sum")
    sleepers = sleep.eq(True).groupby(g).transform("sum")
    mixed = f[["RoomService","Spa","VRDeck"]].gt(0).any(axis=1) & f[["FoodCourt","ShoppingMall"]].gt(0).any(axis=1)
    allowed = ~((home.eq("Earth") & sleep.eq(True) & known & total.eq(0)) | ((size==1)&known&mixed))
    cab = raw.Cabin.str.split("/",expand=True)
    cut = lambda values, bins, labels: pd.cut(values, bins, labels=labels).astype("string").fillna("?")
    spending = np.select([~known, ~paid, mixed, f[["FoodCourt","ShoppingMall"]].gt(0).any(axis=1)],
                         ["partial","none","mixed","retail"], default="personal")
    role = np.select([size==1, spenders==0, spenders==size, paid & (spenders==1), paid],
                     ["solo","all unbilled","all pay","sole payer","among payers"], default="nonpayer beside payers")
    sleepgroup = np.select([size==1, sleepers==0,sleepers==size], ["solo","none recorded sleeping","all sleep"],
                           default="partial sleeping")
    design = dict(home=home, destination=raw.Destination, sleep=sleep, deck=cab[0], side=cab[2],
                  age=cut(age,[-1,12,17,29,49,200],["0-12","13-17","18-29","30-49","50+"]),
                  size=cut(size,[0,1,2,9],["solo","pair","three or more"]), role=role, sleep_group=sleepgroup,
                  party_age_span=cut(age.groupby(g).transform("max")-age.groupby(g).transform("min"),
                                     [-1,0,12,27,200],["same recorded age","1-12","13-27","28+"]),
                  household_decks=cab[0].groupby(g).transform("nunique").clip(upper=2),
                  payment_type=spending, positive_services=f.gt(0).sum(axis=1).clip(upper=3),
                  concentration=cut(f.max(axis=1)/total.replace(0,np.nan),[0,.65,.9,1],["up to 65%","65-90%","90%+"]),
                  missing=raw[["HomePlanet","CryoSleep","Destination","Cabin","Age","VIP",*FEES]].isna().any(axis=1))
    groups = {}
    for key, values in design.items():
        col=pd.Series(np.array(values),dtype="string").fillna("?")
        groups[key]={str(v):(col==v).to_numpy(bool) for v in sorted(col.unique())}
    return groups, allowed.to_numpy(bool)


def candidates(groups, permitted, fold):
    early = (fold >= 0) & (fold < 4)
    names, masks, seen = [], [], set()
    for width in (1,2):
        for aa in combinations(groups,width):
            parts = list(groups[aa[0]].items())
            if width == 2:
                parts = [(f"{aa[0]}={v} & {aa[1]}={z}", a & b)
                         for v,a in parts for z,b in groups[aa[1]].items()]
            else:
                parts = [(f"{aa[0]}={v}",a) for v,a in parts]
            for name, raw in parts:
                mask = raw & permitted
                bits = np.packbits(mask[early]).tobytes()
                if bits in seen or mask[early].sum()<400 or min(mask[fold==k].sum() for k in range(4))<50:
                    continue
                seen.add(bits)
                names.append(name); masks.append(mask)
    order = np.argsort(names)
    return np.array(names)[order], np.stack(masks)[order]


def select(M,fold,p,native,y):
    # All arguments are sliced to the early discovery passengers before a label is passed.
    K = len(M)
    bias = np.empty((4,K)); info=np.empty_like(bias); net=np.zeros_like(bias)
    score = logit(np.clip(p,1e-7,1-1e-7)); margin=p>=.5
    for k in range(4):
        flag=fold==k
        bias[k]=M[:,flag] @ (y[flag]-p[flag])
        info[k]=M[:,flag] @ (p[flag]*(1-p[flag]))
    total=bias.sum(0)
    beta=np.clip(total/(25+info.sum(0)),-.7,.7)
    for k in range(4):
        flag=fold==k
        b=np.clip((total-bias[k])/(25+info.sum(0)-info[k]),-.7,.7)
        new=score[flag][None,:]+b[:,None]>=0
        net[k]=((new==y[flag]) & M[:,flag]).sum(1)-((margin[flag]==y[flag]) & M[:,flag]).sum(1)
    with_native = np.sum(((M @ (y[None,:]-native).T)*np.sign(total[:,None]))>0,axis=1)
    stable=((bias*np.sign(total))>0).sum(0)>=3
    admissible=np.flatnonzero(stable & (with_native>=3))
    if not len(admissible):
        return -1, 0., {}
    ix=admissible[np.lexsort((admissible,-M[admissible].sum(1),-net[:,admissible].min(0),-net[:,admissible].sum(0)))[0]]
    return int(ix),float(beta[ix]),dict(discovery_rows=int(M[ix].sum()),crossfit_net=net[:,ix].astype(int).tolist(),
                                        direction_stable_folds=int((bias[:,ix]*np.sign(total[ix])>0).sum()),
                                        native_same_direction=int(with_native[ix]))


def sham_labels(fold, ids, p, y, seed):
    groups = ids.astype("U4")
    people = {}
    for i, order in enumerate(groups):
        people.setdefault(order,[]).append(i)
    ordered = [np.array(sorted(group,key=lambda i:(p[i],ids[i]))) for group in people.values()]
    avg=np.array([p[g].mean() for g in ordered])
    bins=np.digitize(avg,np.quantile(avg,[.2,.4,.6,.8]))
    strata = {}
    for g,b in zip(ordered,bins):
        assert (fold[g]==fold[g[0]]).all()
        strata.setdefault((int(fold[g[0]]),len(g),int(b)),[]).append(g)
    rng=np.random.default_rng(seed); out=y.copy()
    for entries in strata.values():
        for a,j in zip(entries,rng.permutation(len(entries))):
            out[a]=y[entries[j]]
    assert np.array_equal(np.sort(out),np.sort(y))
    return out
