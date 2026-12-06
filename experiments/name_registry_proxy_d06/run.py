"""Out-of-surname and out-of-first-name auxiliary supervision using registered fields."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.metrics import log_loss,roc_auc_score
from experiments.booking_surname_origin_d05.graph import graph
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/name_registry_proxy_d06"
REPORT=ROOT/"reports/name_registry_proxy_d06"
TARGETS=("minor","lower_deck")
PLANETS=("Earth","Europa","Mars")


def split_classes(value,count,seed):
    unique,idx,sizes=np.unique(value,return_inverse=True,return_counts=True)
    rng=np.random.default_rng(seed)
    order=np.lexsort((rng.random(len(unique)),-sizes))
    buckets=np.zeros(count,int)
    chosen=np.full(len(unique),-1)
    for u in order:
        b=int(buckets.argmin())
        chosen[u]=b
        buckets[b]+=sizes[u]
    return chosen[idx]


def word_features(first,last):
    tokens=Counter()
    for namespace,word in (("g",first),("s",last)):
        padded="^"+word.lower()+"$"
        if not word:
            continue
        for n in (2,3,4):
            for k in range(len(padded)+1-n):
                gram=padded[k:k+n]
                if gram.strip("^$")!=word.lower():
                    tokens[namespace+gram]+=1
    return tokens


def roster():
    fields=["PassengerId","Name","Age","Cabin","HomePlanet","CryoSleep","Destination","VIP",
            "RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
    raw=pd.concat([pd.read_csv(ROOT/f"data/official/{k}.csv",usecols=fields) for k in ("train","test")],ignore_index=True)
    ids,gb,surn,comp,_,home,resolved,_=graph()
    np.testing.assert_array_equal(raw.PassengerId,ids)
    names=raw.Name.fillna("").str.split()
    first=names.str[0].fillna("").to_numpy(str)
    last=names.str[-1].fillna("").to_numpy(str)
    named=(first!="")&(last!="")
    fam_bin=split_classes(comp,4,62071)
    given_bin=split_classes(first,3,62072)
    h=normalize(FeatureHasher(n_features=8192,input_type="dict",alternate_sign=False).transform(
        word_features(a,b) for a,b in zip(first,last,strict=True)),copy=False)
    deck=raw.Cabin.str[0].fillna("?").to_numpy(str)
    age=raw.Age.to_numpy(float)
    proxies=np.full((2,len(ids)),-1,int)
    proxies[0,np.isfinite(age)]=(age[np.isfinite(age)]<18).astype(int)
    ordinary=("EFG","ABCDE","DEF"); lower=("G","CDE","F")
    for p in range(3):
        ix=(home==p)&np.isin(deck,list(ordinary[p]))
        proxies[1,ix]=np.isin(deck[ix],list(lower[p])).astype(int)
    return dict(raw=raw,ids=ids,gb=gb,surn=surn,comp=comp,home=home,resolved=resolved,
                named=named,first=first,last=last,fam=fam_bin,given=given_bin,h=h,proxy=proxies)


def shuffle(y,g,seed):
    rng=np.random.default_rng(seed)
    o=np.argsort(g,kind="stable")
    grouped=np.split(o,np.flatnonzero(np.diff(g[o]))+1)
    sham=y.copy()
    for n in sorted(set(map(len,grouped))):
        dest=np.stack([b for b in grouped if len(b)==n])
        sham[dest]=y[dest[rng.permutation(len(dest))]]
    np.testing.assert_array_equal(np.sort(sham),np.sort(y))
    return sham


def binary(h,bank,ask,labels):
    model=LogisticRegression(C=2.,solver="liblinear",max_iter=150,random_state=441)
    model.fit(h[bank],labels)
    return model.predict_proba(h[ask])[:,1]


def get_rows(tag,ids):
    with np.load(ROOT/"artifacts/tabicl_hierarchical_regions_d04"/f"{tag}_geometry.npz") as z:
        t,q=z["train"],z["q"]
        np.testing.assert_array_equal(z["ids"],ids[q])
    return t,q


def fit_proxies(tag,d):
    ids,home=d["ids"],d["home"]
    t,q=get_rows(tag,ids)
    dest=OUT/f"{tag}_proxy.npz"
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["q"],q);np.testing.assert_array_equal(z["t"],t)
            assert z["protocol"].item()==sha256(REPORT/"protocol.json")
        return
    ix=np.r_[t,q];h=d["h"]
    values=np.full((3,2,len(ix)),np.nan)
    origin=np.full((3,len(ix),3),np.nan)
    size=[]
    for f in range(4):
        for j in range(3):
            inside=(d["fam"][ix]==f)&(d["given"][ix]==j)
            ii=np.flatnonzero(inside)
            base=t[(d["fam"][t]!=f)&(d["given"][t]!=j)&d["named"][t]]
            whom=ix[ii]
            assert not np.isin(d["gb"][base],d["gb"][whom]).any()
            assert not np.isin(d["surn"][base],d["surn"][whom][d["surn"][whom]>=0]).any()
            assert not np.isin(d["first"][base],d["first"][whom]).any()
            labeled=base[home[base]>=0]
            yy=home[labeled]
            primary=np.bincount(yy,minlength=3)/len(yy)
            origin[:,ii,:]=primary
            use=ii[d["named"][whom]]
            shuffled=shuffle(yy,d["gb"][labeled],9211+f*3+j)
            for arm,targets in enumerate((yy,shuffled),start=1):
                ps=np.column_stack([binary(h,labeled,ix[use],(targets==p).astype(int)) for p in range(3)])
                origin[arm,use]=ps/ps.sum(axis=1,keepdims=True)
            for planet in range(3):
                active=ii[home[whom]==planet]
                if not len(active):
                    continue
                named=active[d["named"][ix[active]]]
                for a,attribute in enumerate(d["proxy"]):
                    bank=base[(home[base]==planet)&(attribute[base]>=0)]
                    yy=attribute[bank]
                    prior=yy.mean()
                    assert 0<prior<1
                    values[:,a,active]=prior
                    if len(named):
                        matched=shuffle(yy,d["gb"][bank],9240+a*50+f*3+j+planet)
                        values[1,a,named]=binary(h,bank,ix[named],yy)
                        values[2,a,named]=binary(h,bank,ix[named],matched)
                    size.append([f,j,planet,a,len(bank)])
    assert np.isfinite(origin).all() and np.isfinite(values[:,:,home[ix]>=0]).all()
    temp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp,t=t,q=q,ids=ids[ix],values=values,origin=origin,sizes=size,
                       protocol=sha256(REPORT/"protocol.json"))
    temp.replace(dest)
    print(tag,"auxiliary predictions",len(t),len(q),flush=True)


def recovery_stats(truth,probs):
    chosen=probs.argmax(axis=1)
    return dict(rows=len(chosen),correct=int((chosen==truth).sum()),accuracy=float((chosen==truth).mean()),
                log_loss=float(log_loss(truth,probs,labels=[0,1,2])))


def proxy_report(d):
    ids=d["ids"];all_rows=[];all_p=[];all_h=[];all_k=[]
    for k in range(5):
        with np.load(OUT/f"fold{k}_proxy.npz") as z:
            q=z["q"];n=len(z["t"]);all_rows.extend(q);all_p.append(z["values"][:,:,n:]);all_h.append(z["origin"][:,n:]);all_k.extend([k]*len(q))
    q=np.array(all_rows);k=np.array(all_k);p=np.concatenate(all_p,axis=2);h=np.concatenate(all_h,axis=1)
    assert len(q)==len(np.unique(q))==8532
    home=d["home"][q];known=(home>=0)&d["named"][q]
    report=dict(prior_methods=["name_character_residual_nov18.py","experiments/name_residual_copula_d05/run.py",
               "experiments/booking_surname_origin_d05/graph.py"],proxy={},origin={},selected=[])
    scopes={"all":np.ones(len(q),bool),"early":k!=4,"later":k==4,**{planet:home==n for n,planet in enumerate(PLANETS)}}
    for a,name in enumerate(TARGETS):
        target=d["proxy"][a,q]
        eligible=known&(target>=0)
        results={}
        for key,scope in scopes.items():
            mask=eligible&scope;y=target[mask]
            results[key]={arm:dict(rows=len(y),brier=float(((pr[mask]-y)**2).mean()),
                                  auc=float(roc_auc_score(y,pr[mask])),log_loss=float(log_loss(y,pr[mask])))
                          for arm,pr in zip(("planet_prior","real","shuffled"),p[:,a],strict=True)}
        m=eligible
        loss=(p[0,a,m]-target[m])**2-(p[1,a,m]-target[m])**2
        cc,inv=np.unique(d["comp"][q[m]],return_inverse=True)
        mu=np.bincount(inv,weights=loss)
        count=np.bincount(inv)
        rng=np.random.default_rng(62100+a)
        dr=rng.integers(0,len(cc),size=(1000,len(cc)))
        ci=np.quantile(mu[dr].sum(1)/count[dr].sum(1),[.025,.975]).tolist()
        def beats(key):
            s=results[key]
            return s["real"]["brier"]<min(s["shuffled"]["brier"],s["planet_prior"]["brier"])
        ok=beats("early") and beats("later") and sum(beats(s) for s in PLANETS)>=2 and ci[0]>0
        report["proxy"][name]=dict(scopes=results,surname_bootstrap95=ci,reproducible=bool(ok))
        if ok:report["selected"].append(name)
    for key,scope in scopes.items():
        m=known&scope
        report["origin"][key]={arm:recovery_stats(home[m],hh[m]) for arm,hh in zip(("bank_prior","real","shuffled"),h,strict=True)}
    i=q[known]
    right=h[1,known].argmax(1)==home[known]
    report["origin_graph_masked_families"]=dict(known_named=len(i),correct=int(right.sum()),accuracy=float(right.mean()),
        definition="Each query family's booking/surname graph component and every exact first name in its assigned name bin are withheld from this origin classifier; direct graph copying from its eligible labeled banks reaches zero such families.")
    (REPORT/"proxy_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("selected",report["selected"],"origin",report["origin"]["all"]["real"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("historical","full","report"))
    opt=parser.parse_args()
    d=roster()
    if opt.stage=="historical":
        for tag in ("fold4","fold0","fold1","fold2","fold3"):fit_proxies(tag,d)
        proxy_report(d)
    elif opt.stage=="full":
        fit_proxies("full",d)
    else:proxy_report(d)
