"""One fixed histogram XGBoost fit using the production partner fields."""
from pathlib import Path
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features,CATEGORIES
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from online_iteration_d11 import freeze,replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_trees_d11/xgb'
REPORT=ROOT/'reports/native_trees_d11'
PARAMS=dict(n_estimators=600,max_depth=5,min_child_weight=10,learning_rate=.04,
            subsample=.8,colsample_bytree=.8,reg_lambda=5,random_state=441,n_jobs=1,
            objective='binary:logistic',tree_method='hist',enable_categorical=True)


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    frame,y,groups,ids=build_features()
    rid,ry,parent,known,late=load()
    np.testing.assert_array_equal(ids,rid);np.testing.assert_array_equal(y,ry)
    protocol=dict(method='Native histogram XGBoost on the fixed original15 plus inferred-partner10 fields.',
                  rationale='Depth-wise gradient boosting and categorical partition splits provide a different fit of the production input than symmetric CatBoost trees.',
                  settings=PARAMS,transfer_weight=.5,
                  comparison='Half logit difference versus the production same-feature CatBoost, added to best; no parameter search.',
                  validation='Full fit and one existing fold4 diagnostic; all full predictions reloaded from UBJSON model.',
                  library_path=os.environ.get('DYLD_LIBRARY_PATH'),source_sha256=sha256(Path(__file__)))
    (REPORT/'xgb_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    result={};full_packet=None
    for tag in ['full','fold4']:
        t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
        assert not np.intersect1d(groups[t],groups[q]).size
        table=frame.copy()
        levels={}
        for c in table:
            if c in CATEGORIES:
                levels[c]=sorted(table[c].iloc[t].unique().tolist())
                table[c]=pd.Categorical(table[c],categories=levels[c])
            else:table[c]=table[c].astype(float)
        model=XGBClassifier(**PARAMS);model.fit(table.iloc[t],y[t])
        new=model.predict_proba(table.iloc[q])[:,1].astype(float)
        path=OUT/f'{tag}.ubj';model.save_model(path)
        back=XGBClassifier();back.load_model(path)
        np.testing.assert_array_equal(new,back.predict_proba(table.iloc[q])[:,1])
        source=ROOT/('artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz'
                     if tag=='full' else 'artifacts/booking_party_matching_d06/fold4.npz')
        with np.load(source) as z:
            np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new' if tag=='full' else 'real']
        packet=dict(ids=ids[q],parent=parent[q],old=old,new=new,weight=.5,recipe='increment')
        pred=replay(packet)
        np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,labels=y[t],categories=json.dumps(levels),**packet)
        info=dict(rows=len(q),model_sha256=sha256(path),source_sha256=sha256(source),reload_difference=0)
        if tag=='full':
            full_packet=packet;info['changes']=int(np.sum((pred>=.5)!=(parent[q]>=.5)))
        else:
            info['native']=comparison(y[q],old,new);info['transfer']=comparison(y[q],parent[q],pred)
        result[tag]=info;print(tag,info,flush=True)
    result['seconds']=time.monotonic()-start
    result['proposal']=freeze('xgb_partner',full_packet,
                             dict(method=protocol['method'],study='reports/native_trees_d11/xgb_results.json',
                                  protocol_sha256=sha256(REPORT/'xgb_protocol.json'),full=result['full'],
                                  pilot=result['fold4'],exploratory=True))
    (REPORT/'xgb_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):main()
