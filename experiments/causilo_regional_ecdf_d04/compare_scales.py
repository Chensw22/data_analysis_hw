"""Measure how much of the actual regional input scale survives Causilo's preprocessing."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_regional_ecdf_d04.run import DESIGN,FIELDS,OLD,RELEASE,REPORT,percentile,transform
from experiments.lightpfn_d02.run import load_manifest
sys.path.insert(0,str(RELEASE/"packages"))
from causilo.v1_5.data.columns import CanonicalColumns
from causilo.v1_5.data.encoding import FeatureEncoder
from causilo.v1_5.data.feature_views import FeatureViews


def differences(before, after):
    finite=np.isfinite(before) & np.isfinite(after)
    d=np.abs(before[finite]-after[finite])
    return dict(cells=int(finite.sum()),mean_absolute=float(d.mean()),
                above_1e_5=int((d>1e-5).sum()),maximum=float(d.max()))


def run():
    full, y, _, ids=load_manifest()
    n=len(y)
    x=full.iloc[:n]
    results={}
    with np.load(DESIGN) as d:
        np.testing.assert_array_equal(d["ids"],ids)
        for fold in (4,0):
            allowed=np.flatnonzero(~d["reserved"][:n] & (d["folds"][0,:n]!=fold))
            global_rank=transform(x,allowed)
            before,after=[[] for _ in range(3)],[[] for _ in range(3)]
            local_ranks,global_ranks=[],[]
            changed_positions=[]
            for c in range(6):
                with np.load(OLD/f"fold{fold}_cluster{c}.npz") as z:
                    support,query=z["train"],z["query"]
                if not len(query):
                    continue
                assert np.isin(support,allowed).all()
                orders=[]
                for table,buffer in ((x,before),(global_rank,after)):
                    encoder, encoded=FeatureEncoder.fit(table.iloc[support])
                    canonical=CanonicalColumns.fit(encoded,effective_rows=len(support))
                    orders.append(canonical.order)
                    engine,_=FeatureViews.fit_transform(canonical.transform(encoded))
                    values=engine.transform(canonical.transform(encoder.transform(table.iloc[query])))
                    # Encoded numeric columns follow all encoded categorical columns.
                    num=encoder.numerical_columns
                    wanted=[encoded.shape[1]-len(num)+num.index(table.columns.get_loc(f)) for f in FIELDS]
                    retained=[np.flatnonzero(canonical.order==j)[0] for j in wanted if j in canonical.order]
                    for i,view in enumerate(values):
                        buffer[i].append(view[:,retained].ravel())
                np.testing.assert_array_equal(np.sort(orders[0]),np.sort(orders[1]))
                changed_positions.append([len(query),int(sum(orders[0]!=orders[1])),len(orders[0])])
                local_ranks.append(np.column_stack([percentile(x[name].to_numpy(),support)[query] for name in FIELDS]))
                global_ranks.append(global_rank.iloc[query][list(FIELDS)].to_numpy())
            raw,rank=np.concatenate(local_ranks),np.concatenate(global_ranks)
            results[fold]=dict(queries=len(raw),scaling_population=len(allowed),
                global_vs_local_percentiles=differences(raw,rank),
                canonical_column_slots_changed_by_region=changed_positions,
                positive_query_cells_without_local_positive_support=int((np.isnan(raw) & np.isfinite(rank)).sum()),
                query_native_views={key:differences(np.concatenate(a),np.concatenate(b))
                    for key,a,b in zip(("standardized","robust","rank_gaussian"),before,after)})
    REPORT.mkdir(exist_ok=True)
    (REPORT/"input_scales.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    run()
