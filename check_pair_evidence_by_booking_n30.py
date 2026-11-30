"""Check whether later-order improvements transfer to solo or group bookings and receipt types."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES,ROOT,count
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from tabicl_pair_evidence_n30 import OUT as NEURAL,TAGS
from transfer_calibrated_pair_evidence_n30 import OUT as EVIDENCE

REPORT=ROOT/'reports/nov23_matched_learning_curve/check_pair_evidence_by_booking_n30.json'


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    g=f.PassengerId.str[:4]
    solo=g.map(g.value_counts()).eq(1).to_numpy()
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    strata=dict(single_order=solo,shared_order=~solo,no_charges=~paid,with_charges=paid)
    with np.load(NEURAL/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];all_rows=z['all'];later=z['later']
    n=len(y);wrong=y!=b[:n]
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    with np.load(EVIDENCE/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);scope=z['scope']
        methods={k:z[k] for k in ('pooled_shift','shared_shift','calibrator_contrast')}
    def stats(v,m):
        flags=m&v
        return dict(all=count(flags[:n],all_rows,wrong),later=count(flags[:n],later,wrong),
                    other=count(flags[:n],all_rows&~later,wrong),persistent=count(flags[:n],scope[:n],wrong),
                    test=int(flags[n:].sum()))
    results={};chosen=[]
    for k,three in methods.items():
        majority=three.sum(0)>=2
        table={}
        for name,stratum in strata.items():
            row=stats(majority,stratum)
            by_fit=[stats(p,stratum)['all'] for p in three]
            flag=majority&stratum
            row['interval']=paired_order_uncertainty(g.to_numpy()[:n],all_rows,flag[:n],wrong)['descriptive_95_percent_interval']
            row['by_fit']=dict(zip(TAGS,by_fit))
            table[name]=row
            if (row['all']['fixed']>=row['all']['harmed']+5 and row['other']['fixed']>row['other']['harmed']
                    and row['later']['fixed']>=row['later']['harmed'] and row['test']>0
                    and all(r['fixed']>r['harmed'] for r in by_fit)):
                chosen.append([k,name])
        results[k]=table
    report=dict(results=results,candidates=chosen,method='Four pre-specified broad subgroups. Compare all, later and remaining '
                'orders, and each individual model allocation. These comparisons are exploratory after the later orders '
                'showed a smaller error rate than the entire local evaluation.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(chosen,{k:{g:(v['all'],v['later']) for g,v in values.items()} for k,values in results.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
