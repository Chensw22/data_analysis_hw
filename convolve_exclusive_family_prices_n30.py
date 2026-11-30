"""Check whether a larger, single-family price library transfers to mixed-family bills."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from convolve_single_purchase_prices_n30 import OUT as ITEM, fit, rules
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT = ART/'nov30_convolve_exclusive_family_prices'
REPORT = ROOT/'reports/nov23_matched_learning_curve/convolve_exclusive_family_prices_n30.json'


def run():
    f,y,_,ids,_,conf,base,masks,_,same = data()
    n=len(y)
    index=pd.Index(ids)
    group=f.PassengerId.str[:4].to_numpy()
    origin=f.HomePlanet.fillna('?').to_numpy(str)
    raw=f[FEES].to_numpy()
    # The catalogue includes every service of a completely reported single-family receipt.
    # On mixed receipts calculate the recorded totals only, retaining missing fields in the raw control.
    family=np.zeros_like(raw)
    family[:,0]=np.nansum(raw[:,[1,2]],axis=1)
    family[:,1]=np.nansum(raw[:,[0,3,4]],axis=1)
    mixed=(family[:,0]>0)&(family[:,1]>0)
    complete=np.isfinite(raw).all(1)
    x=np.column_stack(matrices(f))
    b=base['random']
    wrong=y!=b[:n]
    eligible=mixed&~b&same['random']&same['ordered']&(b==base['ordered'])
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as p:
        for key,v in [('ids',ids),('y',y),('b',b)]:np.testing.assert_array_equal(p[key],v)
        scope=p['scope']
        frontier=scope&~p['any']&eligible
    assert (frontier[:n]&wrong).sum()==183
    zones=dict(all=eligible,scope512=scope&eligible,untouched183=frontier)
    for planet in ('Earth','Mars','Europa','?'):
        zones[planet]=eligible&(origin==planet)
        zones['untouched_'+planet]=frontier&(origin==planet)
    def stats(v):
        row={}
        for k,z in zones.items():
            row[k]=dict(**count(v[:n],z[:n]&masks['random']['all'],wrong),test=int((v[n:]&z[n:]).sum()))
        row['later']=count(v[:n],masks['random']['new_orders'],wrong)
        return row
    OUT.mkdir(exist_ok=True)
    results,votes,diagnostics={},{},{}
    for tag in ('random','ordered','extra'):
        current=np.zeros((len(ids),5))
        original=np.zeros((len(ids),5))
        evidence=np.full((len(ids),16),np.nan)
        ns=[]
        for k in range(8):
            with np.load(SPLITS/f'{tag}_{k}.npz') as p:
                t=p['t'];q=index.get_indexer(p['ids'])
                np.testing.assert_array_equal(p['labels'],y[t])
            assert (q>=0).all() and not np.isin(group[t],group[q]).any()
            a,h=t[mixed[t]],q[mixed[q]]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                s,e,num=fit(x,family,origin,t[complete[t]],y,a,h)
                np.savez_compressed(path,ids=ids[h],t=t,y=y[t],sources=num,scores=s,evidence=e)
            with np.load(path) as p,np.load(ITEM/f'{tag}_{k}.npz') as old:
                for pack in [old,p]:
                    for key,v in [('t',t),('ids',ids[h]),('y',y[t])]:np.testing.assert_array_equal(pack[key],v)
                np.testing.assert_array_equal(p['scores'][:,0],old['scores'][:,0])
                current[h]=p['scores'];original[h]=old['scores']
                assert np.isnan(evidence[h]).all()
                evidence[h]=p['evidence']
                ns.append(int(p['sources']))
        assert np.isfinite(evidence[mixed]).all()
        flags=rules(current,b,conf,eligible)
        prev=rules(original,b,conf,eligible)
        flags['two_libraries']=flags['full']&prev['full']
        flags['two_libraries_above_control']=flags['two_libraries']&~flags['raw']
        flags['family_only']=flags['full']&~prev['full']&~flags['raw']
        votes[tag]=flags
        results[tag]={k:stats(v) for k,v in flags.items()}
        diagnostics[tag]=dict(sources=ns)
        for key,z in dict(all=mixed[:n],Earth=mixed[:n]&(origin[:n]=='Earth'),Mars=mixed[:n]&(origin[:n]=='Mars')).items():
            diagnostics[tag][key]=dict(sharp_minus_broad_total=float(evidence[:n][z,0].mean()),
                sharp_minus_broad_given_total=float(evidence[:n][z,1].mean()),
                model_accuracy=((current[:n][z]>0)==y[z,None]).mean(0).tolist())
    repeated={}
    for k in votes['random']:
        ballot=np.stack([v[k] for v in votes.values()])
        for m in (2,3):repeated[f'{m}_{k}']=ballot.sum(0)>=m
    results['replicated']={k:stats(v) for k,v in repeated.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,**repeated)
    REPORT.write_text(json.dumps(dict(method='Second external price catalogue. Learn retail and personal subtotal distributions '
        'from all complete, exclusive-family receipts, including customers using multiple services within one family. '
        'Infer the probability and expected retail/personal allocation of each mixed bill conditioned on the sum. '
        'Compare with the previous five-facility library on identical splits, raw inputs and controls; additionally '
        'require identical correction requests from both libraries or family-only new support. Refer to the '
        'single-purchase-price report for the shared bins, comparison models and regional inventory.',
        diagnostics=diagnostics,results=results),indent=2)+'\n')
    print({k:results['replicated'][k]['untouched183'] for k in ['2_full','2_family_only','2_two_libraries']},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
