"""Change only the regional support and routing of scored four-member Causilo."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.lightpfn_d02.run import DESIGN,load_manifest,model_factory
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import metrics,replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load_four_member,verified_packet

ART=ROOT/"artifacts"
TAG="causilo_tabicl_representation_d03"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
GEOMETRY=ART/"tabicl_row_representation_d03"
OLD=ART/"causilo_four_member_context_d02"
TAB="proposal_rank_first_tabicl_row_representation"
PARENT="proposal_rank_first_four_member_cluster_exploratory"
VERSION="rank_first_causilo_tabicl_representation"
CLIP=1e-7


def replace(base,new,old,ordinary):
    lp,ln,lo,lc=(logit(np.clip(a,CLIP,1.-CLIP)) for a in (base,new,old,ordinary))
    updated=expit(lp+.5*((ln-lc)-(lo-lc)))
    np.testing.assert_allclose(updated,expit(lp+.5*(ln-lo)),atol=2e-15,rtol=0)
    return updated


def infer(factory,x,y,support,query):
    if not len(query):
        return np.array([],float)
    model=factory().set_params(max_context=2048,use_kv_cache=True)
    assert model.device=="cpu" and model.mode=="default" and model.random_state==441
    model.fit(x.iloc[support],y[support])
    assert len(model._engine.state.dataset.ensemble.class_permutations)==4
    return np.concatenate([model.predict_proba(x.iloc[a])[:,1] for a in np.array_split(query,(len(query)+63)//64)]).astype(float)


def scores(tag,x,y,groups,ids,train,query,factory):
    geom=GEOMETRY/f"{tag}_geometry.npz"
    with np.load(geom) as z:
        np.testing.assert_array_equal(train,z["train"])
        np.testing.assert_array_equal(query,z["query"])
        assign,supports=z["assign"],z["support"]
        assert not np.intersect1d(groups[train],groups[query]).size
    with np.load(OLD/f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["train"],train)
        np.testing.assert_array_equal(z["query"],query)
        ordinary=z["p"]
    with np.load(ART/"tabicl_four_view_d03"/f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"],query)
        tab_ordinary=z["p"]
    old,new,tab=(np.full(len(query),np.nan) for _ in range(3))
    for c,support in enumerate(supports):
        q=query[assign==c]
        assert len(np.unique(support))==2048 and np.isin(support,train).all()
        with np.load(GEOMETRY/f"{tag}_cluster{c}.npz") as z:
            np.testing.assert_array_equal(q,z["query"])
            np.testing.assert_array_equal(support,z["support"])
            tab[assign==c]=z["p"]
        with np.load(OLD/f"{tag}_cluster{c}.npz") as z:
            pos=np.searchsorted(query,z["query"])
            np.testing.assert_array_equal(query[pos],z["query"])
            assert np.isnan(old[pos]).all()
            old[pos]=z["p"]
            if tag=="fold4" and c==0:
                chosen=np.linspace(0,len(pos)-1,17,dtype=int)
                test=infer(factory,x,y,z["train"],z["query"][chosen])
                np.testing.assert_allclose(test,z["p"][chosen],atol=3e-5,rtol=0)
        path=OUT/f"{tag}_cluster{c}.npz"
        if not path.exists():
            p=infer(factory,x,y,support,q)
            np.savez_compressed(path,support=support,query=q,ids=ids[q],p=p,geometry_sha256=sha256(geom))
        with np.load(path) as z:
            np.testing.assert_array_equal(q,z["query"])
            np.testing.assert_array_equal(ids[q],z["ids"])
            np.testing.assert_array_equal(support,z["support"])
            assert z["geometry_sha256"].item()==sha256(geom)
            new[assign==c]=z["p"]
    assert all(np.isfinite(a).all() for a in (old,new,ordinary,tab,tab_ordinary))
    return ordinary,old,new,tab_ordinary,tab


def comparison(y,first,second,arms,scope):
    result={}
    for key,v in arms.items():
        a,b,c=[(p[scope]>=.5)==y[scope] for p in (first,second,v)]
        result[key]=dict(vs_59260190=metrics(y,first,v,scope),vs_59298023=metrics(y,second,v,scope),
                         both_wrong_fixed=int((~a & ~b & c).sum()),both_right_harmed=int((a & b & ~c).sum()))
    return result


def freeze(ids,base,ordinary,old,new,score,info):
    name="proposal_"+VERSION
    dest,signed=ART/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,base=base,ordinary=ordinary,old=old,new=new)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored=replace(z["base"],z["new"],z["old"],z["ordinary"])
    np.testing.assert_array_equal(score,restored)
    file=dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(file,index=False)
    probabilities=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(probabilities,index=False)
    reread=pd.read_csv(probabilities,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(reread.probability,score)
    np.testing.assert_array_equal(reread.reload_probability,restored)
    np.testing.assert_array_equal(pd.read_csv(file).Transported,score>=.5)
    manifest=dict(**validate_submission(file,ROOT/"data/official/test.csv"),training_rows=8693,version=VERSION,
                  parent_submission_ref=info["selected_reference"],changed=int(((base>=.5)!=(score>=.5)).sum()),
                  model_sha256=sha256(packet),reload_difference=0)
    for folder in (dest,signed):
        for key,doc in (("manifest",manifest),("selection",dict(version=VERSION,**info))):
            (folder/f"{key}.json").write_text(json.dumps(doc,indent=2)+"\n")


def net(m):
    return m["fixed"]-m["harmed"]


def main():
    x,y,groups,ids=load_manifest()
    rid,truth,parent,known,late=load_four_member()
    n=len(y)
    np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,truth)
    cp,_=verified_packet(PARENT,"prediction_packet.npz","59260190","0.83376")
    tp,tcsv=verified_packet(TAB,"prediction_packet.npz","59298023","0.83376")
    factory=model_factory("causilo_full")
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    second=np.full(n,np.nan)
    candidates={key:np.full(n,np.nan) for key in ("replace_causilo","replace_causilo_keep_tabicl")}
    component={key:np.full(n,np.nan) for key in ("ordinary","old","new")}
    report=dict(reference="59260190",additional_reference="59298023",source_sha256={"59260190":sha256(cp),"59298023":sha256(tp)},
                design="For the six regions in the frozen TabICL row-interaction representation, run Causilo four-member "
                       "CPU using identical support and routing. With unchanged ordinary scores compare its regional "
                       "contrast to the original regional contrast. Add one half of this difference to the 59260190 "
                       "base and, in a paired second arm, keep the scored 59298023 TabICL increment on top.",
                selection="If both pilot arms lose at least eight versus their own baseline, stop. After five folds "
                          "prefer the arm with higher accuracy on the same rows, ties favor the single-model arm. "
                          "Full-fit only a positive change versus the selected arm's own scored baseline.",folds={})
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        k=None if tag=="full" else int(tag[-1])
        train=np.arange(n) if k is None else np.flatnonzero((fold!=k)&~reserved)
        query=np.arange(n,len(ids)) if k is None else np.flatnonzero((fold==k)&known)
        ordinary,old,new,ta,tb=scores(tag,x,y,groups,ids,train,query,factory)
        tab=replay(parent[query],ta,tb,.5,CLIP)
        bases={"replace_causilo":parent[query],"replace_causilo_keep_tabicl":tab}
        if k is None:
            with np.load(cp) as z:
                np.testing.assert_array_equal(ordinary,z["ordinary4"])
                np.testing.assert_array_equal(old,z["cluster4"])
            with np.load(tp) as z:
                np.testing.assert_array_equal(ta,z["ordinary"])
                np.testing.assert_array_equal(tb,z["local"])
            np.testing.assert_array_equal(tcsv.Transported,tab>=.5)
            key=report["selected_arm"]
            active=bases[key]
            score=replace(active,new,old,ordinary)
            raw=pd.DataFrame(dict(PassengerId=ids[n:],Transported=score>=.5)).to_csv(index=False)
            digest=hashlib.sha256(raw.encode()).hexdigest()
            receipts=[json.loads(f.read_text()) for f in (ROOT/"reports").glob("*/online_attempts/*.json")]
            duplicates=[r["submission_ref"] for r in receipts if r.get("file_sha256")==digest and r.get("submission_ref")]
            report["test"]=dict(vs_59260190=int(((score>=.5)!=(parent[n:]>=.5)).sum()),
                                vs_59298023=int(((score>=.5)!=(tab>=.5)).sum()),duplicate_refs=duplicates)
            if not duplicates:
                freeze(ids[n:],active,ordinary,old,new,score,report)
        else:
            second[query]=tab
            for name,v in bases.items():
                candidates[name][query]=replace(v,new,old,ordinary)
            for name,v in (("ordinary",ordinary),("old",old),("new",new)):
                component[name][query]=v
            mask=np.isin(np.arange(n),query)
            covered=np.isfinite(second)
            def evaluate(scope):
                return dict(arms=comparison(y,parent[:n],second,candidates,scope),
                            expert_vs_old=metrics(y,component["old"],component["new"],scope),
                            expert_vs_ordinary=metrics(y,component["ordinary"],component["new"],scope))
            report["folds"][tag]=evaluate(mask)
            report["evaluated"],report["later"]=evaluate(covered),evaluate(late)
        print(tag,report.get("test",report["evaluated"]),flush=True)
        if k==3:
            np.testing.assert_array_equal(np.isfinite(second),known)
            arms=report["evaluated"]["arms"]
            select=max(arms,key=lambda a:arms[a]["vs_59260190"]["correct_after"])
            report["selected_arm"]=select
            report["selected_reference"]="59260190" if select=="replace_causilo" else "59298023"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if k==0:
            a=report["evaluated"]["arms"]
            if net(a["replace_causilo"]["vs_59260190"])<=-8 and net(a["replace_causilo_keep_tabicl"]["vs_59298023"])<=-8:
                break
        if k==3 and net(arms[select]["vs_"+report["selected_reference"]])<=0:
            break


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        main()
