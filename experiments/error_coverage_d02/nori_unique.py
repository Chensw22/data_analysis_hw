"""Measure actionable Nori dissent and check its added confidence signal on later unseen bookings."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scored_context_incumbent import load_cluster

ART=ROOT/"artifacts"
OUT=ROOT/"reports/error_coverage_d02"


def change(mask,wrong):
    return dict(rows=int(mask.sum()),fixed=int(np.sum(mask & wrong)),harmed=int(np.sum(mask & ~wrong)))


def run():
    panel=pd.read_csv(OUT/"passenger_coverage.csv.gz")
    audit=json.loads((OUT/"audit.json").read_text())
    ids,yfull,pfull,known,laterfull=load_cluster()
    n=len(yfull)
    y,p,later=yfull[known].astype(bool),pfull[:n][known],laterfull[known]
    np.testing.assert_array_equal(ids[:n][known],panel.PassengerId)
    np.testing.assert_array_equal(y,panel.y)
    current=p>=.5
    np.testing.assert_array_equal(current,panel.incumbent)
    wrong=current!=y
    others=["old_anchor",*(n for f in ("legacy_28","scored_causilo","LightPFN","TabFM","TabICL")
                           for n in audit["included"][f])]
    agreement=(panel[others].to_numpy()==current[:,None]).all(1)
    with np.load(ART/"dec02_retrain_nori_fare_contexts/reserved-raw-80971_aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        scores=z["probabilities"][:n,:2][known]
    vote=scores>=.5
    opposite=vote!=current[:,None]
    eligible=agreement & opposite.any(1)
    gr=panel.PassengerId.str[:4].to_numpy()
    populations={"all":np.ones(len(y),bool),"earlier":~later,"later":later}
    def report_mask(m):
        return {name:change(m & pop,wrong) for name,pop in populations.items()}
    direct={name:report_mask(agreement & rule) for name,rule in (
        ("any",opposite.any(1)),("both",opposite.all(1)),("raw",opposite[:,0]),("fare",opposite[:,1]))}
    assert direct["any"]["all"]["fixed"]==37
    cohorts={c:report_mask(eligible & (panel.cohort==c)) for c in sorted(set(panel.cohort))}
    # Prespecified single marginal-information test; no claim that gate development was blind.
    # Only OOF scores of eligible earlier bookings are used for fitting; the later fold is excluded.
    nori_against=np.where(current[:,None],1.-scores,scores).max(1)
    conf=np.abs(logit(np.clip(p,.001,.999)))
    X=np.column_stack([conf,logit(np.clip(nori_against,.001,.999))])
    selector={}
    for name,columns in (("incumbent_margin_only",1),("incumbent_plus_nori_margin",2)):
        estimated=np.full(len(y),np.nan)
        for k in range(5):
            held=eligible & (panel.fold.to_numpy()==k)
            train=eligible & ~later & ~held
            assert not np.intersect1d(gr[train],gr[held]).size
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500))
            model.fit(X[train,:columns],wrong[train])
            estimated[held]=model.predict_proba(X[held,:columns])[:,1]
        np.testing.assert_array_equal(np.isfinite(estimated),eligible)
        selector[name]={}
        for period,scope in populations.items():
            m=eligible & scope
            selector[name][period]=change(m & (estimated>=.5),wrong) | {"eligible":int(m.sum()),
                "log_loss":float(log_loss(wrong[m],estimated[m]))}
        panel[name+"_risk"]=estimated
    historical={}
    with np.load(ART/"nov26_nori_fare_party/aligned.npz") as z:
        np.testing.assert_array_equal(ids[:n],z["passenger"])
        np.testing.assert_array_equal(yfull,z["y"])
        np.testing.assert_array_equal(z["known"],known)
        old=panel.old_anchor.to_numpy()
        assert len(np.unique(z["fold"]))==8
        for var,file in (("raw","raw_test"),("own","own_test")):
            historical[var]={}
            v=z[var][known]>=.5
            for pname,parent in (("59199611",old),("59258194",current)):
                historical[var][pname]={region:change((v!=parent)&mask,parent!=y) for region,mask in populations.items()}
            with np.load(ART/f"nov26_nori_fare_party/{file}.npz") as test:
                np.testing.assert_array_equal(test["passenger"],ids[n:])
                np.testing.assert_array_equal(test["t"],np.arange(n))
                assert test["p"].shape==(4277,)
                historical[var]["full_fit_test_changes_vs_59258194"]=int(np.sum((test["p"]>=.5)!=(pfull[n:]>=.5)))
    with np.load(ART/"dec02_retrain_nori_fare_contexts/full_reserved.npz") as z:
        assert len(z["train"])==7659 and len(z["query"])==5311
        train=ids[z["train"]]
        np.testing.assert_array_equal(z["ids"],ids[z["query"]])
        assert not np.intersect1d(train,ids[:n][laterfull]).size
    report=dict(reference="59258194",shape={"known":len(y),"eligible":int(eligible.sum())},observable=direct,
                cohorts=cohorts,selector=selector,historical_eight_fold=historical,
                rule="Current and old anchor, all 28 old edits, seven scored Causilo releases and all LightPFN/TabFM/TabICL votes must agree. At least one raw/fare Nori must oppose. No outcomes in this selection.",
                test="Standardized logistic C=0.5, unconditional intercept, fixed flip threshold 0.5, no search. Compare current absolute margin alone against also using maximum Nori opposition score. Fit on other earlier orders. Later 14 selected passengers never enter a fit. Earlier folds share upstream training data and are diagnostic. These historical labels have been used in previous model selection.",
                provenance="11/26 saved eight-fold raw/fare Nori and separate test fits on all 8693; verify full test predictions but keep them out of the comparable five-fold pool. 12/02's reserved panel uses 3072 training passengers per fold. Its full_reserved cache uses only 7659 training passengers for 5311 later+test queries. Historical route_new_foundation_votes.py evaluated fare Nori with three partners against 59199611; recover_scored_incumbent_amplitude_d02.py reconstructs an older ancestor with historical Nori fare as an input. No earlier exact Nori-only dissent pair versus 59258194 was found.")
    (OUT/"nori_unique.json").write_text(json.dumps(report,indent=2)+"\n")
    columns=["PassengerId","fold","later","cohort","y","incumbent","nori_raw","nori_fare",
             "incumbent_margin_only_risk","incumbent_plus_nori_margin_risk"]
    panel.loc[eligible,columns].to_csv(OUT/"nori_unique_passengers.csv",index=False)
    print(direct["any"],selector,flush=True)


if __name__=="__main__":
    run()
