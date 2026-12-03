"""Compare complete one-hot coding for two nominal manifest fields with native Causilo coding."""
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import load_four_member

ART = ROOT/"artifacts"
OUT = ART/"causilo_nominal_fields_d03"
REPORT = ROOT/"reports/causilo_nominal_fields_d03"
FIELDS = ("HomePlanet","Destination")
CLIP = 1e-7


def nominal(x, fit):
    columns = []
    categories = {}
    for col in x:
        if col not in FIELDS:
            columns.append(x[col])
            continue
        levels = sorted(x[col].iloc[fit].dropna().unique().tolist())
        categories[col] = levels
        observed = x[col].isin(levels)
        for label in levels:
            indicator = (x[col]==label).astype("Float64").to_numpy(dtype=float,na_value=np.nan)
            indicator[~observed] = np.nan
            columns.append(pd.Series(indicator,name=col+" "+label,index=x.index))
        block = pd.concat(columns[-len(levels):],axis=1)
        assert (block[observed].sum(axis=1)==1.).all() and block[~observed].isna().all().all()
    encoded = pd.concat(columns,axis=1)
    assert encoded.shape[1]==19 and len(categories)==2
    pd.testing.assert_frame_equal(x.drop(columns=list(FIELDS)),encoded[x.drop(columns=list(FIELDS)).columns])
    return encoded,categories


def change(base,original,new):
    odds = lambda p: logit(np.clip(np.array(p,dtype=float),CLIP,1-CLIP))
    return expit(odds(base) + .5*(odds(new)-odds(original)))


def infer(factory,x,y,ids,train,query,file):
    encoding,vocab = nominal(x,train)
    if not file.exists():
        start = monotonic()
        model = factory()
        assert model.mode=="default" and model.max_context is None and model.device=="cpu"
        model.fit(encoding.iloc[train],y[train])
        assert len(model._engine.state.dataset.ensemble.class_permutations)==4
        probability = model.predict_proba(encoding.iloc[query])[:,1]
        assert np.isfinite(probability).all()
        selected = np.linspace(0,len(query)-1,11,dtype=int)
        check = model.predict_proba(encoding.iloc[query[selected]])[:,1]
        np.testing.assert_allclose(check,probability[selected],atol=3e-5,rtol=0)
        np.savez_compressed(file,train=train,ids=ids[query],query=query,p=probability,seconds=monotonic()-start,
                            repeat_max=float(np.abs(check-probability[selected]).max()),columns=encoding.columns.to_numpy(str))
    with np.load(file) as z:
        np.testing.assert_array_equal(z["train"],train)
        np.testing.assert_array_equal(z["ids"],ids[query])
        np.testing.assert_array_equal(z["query"],query)
        np.testing.assert_array_equal(z["columns"],encoding.columns.to_numpy(str))
        return z["p"],dict(vocabulary=vocab,seconds=float(z["seconds"]),repeat_max=float(z["repeat_max"]))


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    factory = model_factory("causilo_full")
    x,y,g,ids = load_manifest()
    rid,truth,parent,known,later = load_four_member()
    np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,truth)
    n = len(y)
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(g,z["group"])
        fold,reserved = z["folds"][0],z["reserved"]
    with np.load(ART/"causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        native = z["causilo_full"][:n]
    result = np.full(n,np.nan)
    report = dict(reference=59260190,device="CPU",threads=2,mode="default four members, unlimited context, seed 441",
                  design="Each nominal field contributes three complete binary indicators. Missing values remain "
                         "missing across the corresponding three columns. Vocabulary is fitted only on each "
                         "training fold. The other thirteen features retain their position relative to one another "
                         "and their values. Test the raw change and add half its logit delta to the scored incumbent.",
                  pilot="Evaluate later fold 4 and early fold 0. Stop at two if both the raw and transferred "
                        "changes are non-positive in both and at least one strictly regresses. Otherwise expand.",
                  folds={})
    for k in (4,0,1,2,3):
        t = np.flatnonzero((fold[:n]!=k)&~reserved[:n])
        q = np.flatnonzero((fold[:n]==k)&known)
        assert not np.isin(g[t],g[q]).any()
        with np.load(ART/f"causilo_full_d02/fold{k}.npz") as z:
            np.testing.assert_array_equal(t,z["train"])
            allq = np.flatnonzero(fold==k)
            np.testing.assert_array_equal(ids[allq],z["ids"])
            np.testing.assert_array_equal(z["p"][np.searchsorted(allq,q)],native[q])
        result[q],checks = infer(factory,x,y,ids,t,q,OUT/f"fold{k}.npz")
        shifted = change(parent[q],native[q],result[q])
        report["folds"][str(k)] = dict(raw=comparison(y[q],native[q],result[q]),
                                       transfer=comparison(y[q],parent[q],shifted),**checks)
        print("fold",k,report["folds"][str(k)],flush=True)
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if k==0:
            pilot = [v[key]["net"] for v in report["folds"].values() for key in ("raw","transfer")]
            if max(pilot)<=0 and min(pilot)<0:
                break
    covered = np.isfinite(result)
    report["pooled"] = dict(raw=comparison(y[covered],native[covered],result[covered]),
                            transfer=comparison(y[covered],parent[:n][covered],
                                                change(parent[:n][covered],native[covered],result[covered])))
    report["all_folds_complete"] = bool(np.array_equal(covered,known))
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("pooled",report["pooled"],flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
