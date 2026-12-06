"""Disjoint given/surname morphology and leave-origin-field-out validation."""
import json
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize

from run import (OUT,REPORT,PLANETS,roster,get_rows,word_features,binary,recovery_stats)
from transport import classifier,native,statistics
from experiments.lightpfn_d02.run import load_manifest
from experiments.catboost_single_missing_d03.run import CATEGORIES


def part_matrix(d,first_only):
    pairs=((a,"") if first_only else ("",b) for a,b in zip(d["first"],d["last"],strict=True))
    return normalize(FeatureHasher(n_features=8192,input_type="dict",alternate_sign=False).transform(
        word_features(a,b) for a,b in pairs),copy=False)


def parts(d,t,q,matrices):
    home=d["home"]
    output=np.empty((2,len(q),3))
    for f in range(4):
        for j in range(3):
            m=(d["fam"][q]==f)&(d["given"][q]==j)
            local=np.flatnonzero(m)
            if not len(local):continue
            train=t[(d["fam"][t]!=f)&(d["given"][t]!=j)&d["named"][t]&(home[t]>=0)]
            ask=q[local];yy=home[train]
            for mode,h in enumerate(matrices):
                ps=np.column_stack([binary(h,train,ask,(yy==k).astype(int)) for k in range(3)])
                output[mode,local]=ps/ps.sum(axis=1,keepdims=True)
    return output


def main():
    d=roster()
    x,truth,groups,ids=load_manifest()
    np.testing.assert_array_equal(ids,d["ids"])
    for c in CATEGORIES:x[c]=x[c].fillna("__MISSING__").astype(str)
    hm=[part_matrix(d,True),part_matrix(d,False)]
    rows=[];born=[];solo_parts=[];counter=[];folds=[]
    for tag in ["fold4","fold0","fold1","fold2","fold3","full"]:
        t,q=get_rows(tag,ids)
        selected=d["named"][q]&(d["home"][q]>=0) if tag!="full" else d["named"][q]&(d["resolved"][q]<0)
        local=np.where(selected)[0]
        query=q[local]
        with np.load(OUT/f"{tag}_proxy.npz") as z:
            combined=z["origin"][:,len(t)+local]
            np.testing.assert_array_equal(z["ids"][len(t)+local],ids[query])
        separate=parts(d,t,query,hm)
        if tag=="full":
            test=[dict(id=ids[k],given=PLANETS[separate[0,i].argmax()],surname=PLANETS[separate[1,i].argmax()],
                       both=PLANETS[combined[1,i].argmax()],given_max=float(separate[0,i].max()),
                       surname_max=float(separate[1,i].max()),both_max=float(combined[1,i].max()))
                  for i,k in enumerate(query)]
            continue
        # Paired counterfactual. Future queries in these families were registered,
        # but both the exact surname and the entire given name were absent from
        # the auxiliary bank. Only the HomePlanet input is hidden from this tree.
        model=classifier(x,truth,t)
        frame=x.iloc[query].copy()
        actual=native(model,frame)
        frame["HomePlanet"]="__MISSING__"
        hidden=native(model,frame)
        conditional=[]
        for planet in PLANETS:
            frame["HomePlanet"]=planet
            conditional.append(native(model,frame))
        conditional=np.array(conditional).T
        cn=[actual,hidden]
        for h in combined:
            cn.append((conditional*h).sum(axis=1))
        rows.extend(query);folds.extend([int(tag[-1])]*len(query));born.append(combined);solo_parts.append(separate);counter.append(np.stack(cn))
        print(tag,len(query),flush=True)
    rows=np.array(rows);folds=np.array(folds);born=np.concatenate(born,axis=1);parts_p=np.concatenate(solo_parts,axis=1)
    counter=np.concatenate(counter,axis=1)
    agree=parts_p[0].argmax(axis=1)==parts_p[1].argmax(axis=1)
    sets={"all":np.ones(len(rows),bool),"earlier":folds!=4,"later":folds==4,"parts_agree":agree}
    report=dict(known_origin={},masked_origin_transport={},test_unresolved_named=test,
                method="Same outer training rows, family-component and exact-given-name exclusions. Separate character namespaces fit with identical fixed C=2. No candidate was selected from observed outcomes. For the masked carrier test only the held passenger's HomePlanet is hidden; prior real-manifest information in unrelated tree inputs remains.")
    for label,m in sets.items():
        report["known_origin"][label]={name:recovery_stats(d["home"][rows[m]],p[m])
                        for name,p in (("given_only",parts_p[0]),("surname_only",parts_p[1]),("given_plus_surname",born[1]))}
        report["masked_origin_transport"][label]={name:statistics(truth[rows],counter[1],p,m)
                       for name,p in zip(("observed_oracle","masked","prior_expected","real_expected","shuffled_expected"),counter,strict=True)}
    (REPORT/"origin_parts.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(OUT/"origin_parts_and_masked_tree.npz",q=rows,ids=ids[rows],fold=folds,given=parts_p[0],
                        surname=parts_p[1],combined=born[1],masked_predictions=counter)
    print(report["known_origin"]["all"],"test",test,flush=True)


if __name__=="__main__":
    main()
