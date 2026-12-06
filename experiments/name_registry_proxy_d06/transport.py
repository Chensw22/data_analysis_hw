"""Test out-of-family registration proxies as additional inputs to the existing transport tree."""
import json

import numpy as np
from scipy.special import expit,logit
from catboost import CatBoostClassifier
from run import ROOT,REPORT,OUT,TARGETS,PLANETS,roster,get_rows,fit_proxies
from experiments.catboost_single_missing_d03.run import CATEGORIES,SETTINGS
from experiments.lightpfn_d02.run import load_manifest
from experiments.causilo_full_control_d03.run import comparison
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from kaggle_workflow import sha256


def odds(p):
    return logit(np.clip(p,1e-7,1-1e-7))


def transfer(anchor,base,alt):
    delta=odds(alt)-odds(base)
    return np.where(delta==0,anchor,expit(odds(anchor)+.5*delta))


def scopes(d,q,folds):
    raw=d["raw"].iloc[q]
    fees=raw[["RoomService","Spa","VRDeck","FoodCourt","ShoppingMall"]].to_numpy(float)
    solo=np.bincount(d["gb"])[d["gb"][q]]==1
    result={"all":np.ones(len(q),bool),"later":folds==4,"early":folds!=4,
        "mixed_solo":solo&np.isfinite(fees).all(axis=1)&(fees[:,:3].sum(axis=1)>0)&(fees[:,3:].sum(axis=1)>0),
        "missing_registration":raw[["Age","CryoSleep","HomePlanet","Cabin","Destination","VIP"]].isna().any(axis=1).to_numpy(),
        "missing_proxy_field":raw[["HomePlanet","Age","Cabin"]].isna().any(axis=1).to_numpy(),
        "missing_age":raw.Age.isna().to_numpy(),"missing_cabin":raw.Cabin.isna().to_numpy(),
        "missing_origin":d["home"][q]<0,"missing_origin_graph_unresolved_named":(d["resolved"][q]<0)&d["named"][q]}
    result.update({f"fold{k}":folds==k for k in range(5)})
    return result


def statistics(truth,base,new,m):
    if not m.any():return {"rows":0,"net":0,"fixed":0,"harmed":0}
    y=truth[m];a=base[m];b=new[m]
    if np.unique(y).size==2:return comparison(y,a,b)
    ok=(a>=.5)==y;updated=(b>=.5)==y
    return dict(rows=len(y),correct_before=int(ok.sum()),correct_after=int(updated.sum()),
                fixed=int((~ok&updated).sum()),harmed=int((ok&~updated).sum()),net=int(updated.sum()-ok.sum()))


def classifier(x,y,bank):
    model=CatBoostClassifier(**{**SETTINGS,"thread_count":1})
    model.fit(x.iloc[bank],y[bank],cat_features=[c for c in x if c in CATEGORIES])
    return model


def native(model,x):
    return model.predict_proba(x,thread_count=1)[:,1]


def process(tag,d,x,y,selected):
    ids=d["ids"];t,q=get_rows(tag,ids);ix=np.r_[t,q]
    packet=OUT/f"{tag}_proxy.npz"
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids[ix]);np.testing.assert_array_equal(z["t"],t)
        values,origin=z["values"],z["origin"][:,len(t):]
    dest=OUT/f"{tag}_transport.npz"
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["q"],q);assert z["proxy_hash"].item()==sha256(packet)
            np.testing.assert_array_equal(z["names"],selected)
        return
    base_model=classifier(x,y,t)
    baseline=native(base_model,x.iloc[q])
    with np.load(ROOT/"artifacts/booking_surname_origin_d05"/f"{tag}_refit_tree.npz") as old:
        np.testing.assert_array_equal(old["q"],q)
        np.testing.assert_allclose(baseline,old["p"][0,0],atol=1e-12,rtol=0)
    # Query the same ordinary tree with only the missing origin filled for truly
    # graph-unresolved rows; average mutually exclusive categorical forecasts.
    active=(d["resolved"][q]<0)&d["named"][q]
    weighted=np.tile(baseline,(3,1))
    if active.any():
        test=x.iloc[q[active]].copy()
        conditional=[]
        for planet in PLANETS:
            test["HomePlanet"]=planet
            conditional.append(native(base_model,test))
        for arm in range(3):
            weighted[arm,active]=(np.array(conditional).T*origin[arm,active]).sum(axis=1)
    native_proxy=[]
    if tag!="full":
        for arm in (1,2):
            table=x.iloc[ix].reset_index(drop=True).copy()
            for name in selected:
                a=TARGETS.index(name)
                scores=odds(values[arm,a])-odds(values[0,a])
                scores=np.nan_to_num(scores,nan=0.)
                table["name_proxy_"+name]=scores
            model=classifier(table,y[t],np.arange(len(t)))
            native_proxy.append(native(model,table.iloc[len(t):]))
    tmp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,t=t,q=q,ids=ids[q],base=baseline,p=np.array(native_proxy),fallback=weighted,active=active,
                        names=selected,proxy_hash=sha256(packet))
    tmp.replace(dest)
    print(tag,len(q),"unresolved named",active.sum(),flush=True)


def main():
    selected=json.loads((REPORT/"proxy_results.json").read_text())["selected"]
    inputs=selected if selected else list(TARGETS)
    d=roster()
    x,y,groups,ids=load_manifest()
    np.testing.assert_array_equal(ids,d["ids"])
    aid,truth,members,known,late=load_members()
    np.testing.assert_array_equal(aid,ids);np.testing.assert_array_equal(truth,y)
    anchor=members.mean(axis=0)
    for cat in CATEGORIES:x[cat]=x[cat].fillna("__MISSING__").astype(str)
    fit_proxies("full",d)
    for tag in ["fold4","fold0","fold1","fold2","fold3","full"]:
        process(tag,d,x,y,inputs)
    qlist=[];foldlist=[];baselist=[];predlist=[];falllist=[]
    for k in range(5):
        with np.load(OUT/f"fold{k}_transport.npz") as z:
            qlist.extend(z["q"]);foldlist.extend([k]*len(z["q"]));baselist.append(z["base"])
            predlist.append(z["p"]);falllist.append(z["fallback"])
    q=np.array(qlist);folds=np.array(foldlist);base=np.concatenate(baselist)
    np.testing.assert_array_equal(np.sort(q),np.flatnonzero(known))
    pred=np.hstack(predlist);fall=np.hstack(falllist);masks=scopes(d,q,folds)
    report=dict(reproducible_proxy=selected,evaluated_proxy=inputs,exploratory_only=not bool(selected),
                transport={},origin_fallback={},method="Use 15-field seed-441 CatBoost and the original equally weighted four-forecast mean; half paired log-odds increment. Fallback actions only for a named traveller outside all existing graph resolutions.")
    for group,variants in (("transport",dict(real=pred[0],shuffled=pred[1])),
                           ("origin_fallback",dict(prior=fall[0],real=fall[1],shuffled=fall[2]))):
        for arm,value in variants.items():
            trans=transfer(anchor[q],base,value)
            report[group][arm]={scope:dict(native=statistics(y[q],base,value,mask),
                                          transfer=statistics(y[q],anchor[q],trans,mask)) for scope,mask in masks.items()}
    with np.load(OUT/"full_transport.npz") as pred,np.load(OUT/"full_proxy.npz") as px:
        tq=pred["q"];active=pred["active"];ix=np.flatnonzero(active);b=pred["base"];v=pred["fallback"]
        info=[]
        for i in ix:
            post=px["origin"][1,len(y)+i]
            info.append(dict(id=ids[tq[i]],predicted_origin=PLANETS[post.argmax()],posterior=post.tolist(),
                             before=float(b[i]),real_expected=float(v[1,i]),null_expected=float(v[2,i])))
        missing=d["home"][tq]<0;unknown=d["resolved"][tq]<0
        report["full_test_fallback"]=dict(test=len(tq),missing=int(missing.sum()),graph_resolved=int((missing&~unknown).sum()),
            unresolved=int(unknown.sum()),named=int(active.sum()),rows=info,
            conditional_tree_hard_changes=[int(((v[arm]>=.5)!=(b>=.5)).sum()) for arm in range(3)],
            reference_hard_changes=[int(((transfer(anchor[tq],b,v[arm])>=.5)!=(anchor[tq]>=.5)).sum()) for arm in range(3)])
    (REPORT/"transport_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("selected",selected,"full-test new coverage",report["full_test_fallback"]["named"])
    print({k:(i["all"]["native"]["net"],i["all"]["transfer"]["net"]) for k,i in report["transport"].items()})


if __name__=="__main__":
    main()
