"""Compare observed outcomes in disjoint bookings with similar service proportions and different budgets."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from age_hazard_evidence_n29 import ART, ROOT
from infer_budget_at_fixed_composition_n30 import design

REPORT=ROOT/'reports/nov23_matched_learning_curve/match_observed_proportions_and_budget_n30.json'


def pairs(f,z,total,face,eligible):
    # All thresholds and matching depend only on observed attributes.
    idx=np.flatnonzero(eligible & (total>0) & f.Age.notna().to_numpy())
    g=f.PassengerId.str[:4].to_numpy();age=f.Age.to_numpy()
    retail=z[:,1]+z[:,2]
    keys=pd.DataFrame(dict(face=face[idx],origin=f.HomePlanet.fillna('?').to_numpy()[idx],
                           cryo=f.CryoSleep.astype('string').fillna('?').to_numpy()[idx],
                           retail_dominant=retail[idx]>.5))
    edges=[]
    for cell in keys.groupby(list(keys)).indices.values():
        row=idx[cell]
        a,b=np.triu_indices(len(row),1)
        aa,bb=row[a],row[b]
        ratio=total[aa]/total[bb]
        wide=np.maximum(ratio,1/ratio)
        ok=(g[aa]!=g[bb])&(abs(age[aa]-age[bb])<=8)&(wide>=1.5)&(wide<=4)
        aa,bb=aa[ok],bb[ok]
        distance=np.linalg.norm(np.sqrt(z[aa,:5])-np.sqrt(z[bb,:5]),axis=1)/np.sqrt(2)
        for i,j,dist in zip(aa[distance<=.08],bb[distance<=.08],distance[distance<=.08],strict=True):
            sort_key=dist+.002*abs(age[i]-age[j])
            lo,hi=(i,j) if total[i]<total[j] else (j,i)
            edges.append((sort_key,lo,hi))
    used=set();matched=[]
    for _,lo,hi in sorted(edges):
        if g[lo] in used or g[hi] in used:continue
        used.update([g[lo],g[hi]])
        matched.append((lo,hi))
    return np.asarray(matched,dtype=int).reshape(-1,2)


def run():
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as s:
        y,known=s['y'],s['known'];n=len(y)
        common=s['historical_quiet']|s['other_common']
        scope=common&~(s['votes'].sum(0)>=2).any(1)
        ids=s['ids']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/k) for k in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    _,z,total,face,_=design(f)
    report={}
    for name,active in dict(all=known,unopposed=known&scope[:n]).items():
        take=pairs(f,z,total,face,np.r_[active,np.zeros(len(f)-n,bool)])
        a,b=take.T
        retail=z[b,1]+z[b,2]
        def measure(sel):
            lo,hi=a[sel],b[sel]
            more=int((y[hi]&~y[lo]).sum());less=int((~y[hi]&y[lo]).sum())
            return dict(pairs=len(lo),median_higher_to_lower_budget_ratio=float(np.median(total[hi]/total[lo])),
                fraction_transported_low=float(y[lo].mean()),fraction_transported_high=float(y[hi].mean()),
                higher_only_transported=more,lower_only_transported=less,
                paired_exact_p=binomtest(more,more+less).pvalue if more+less else 1.)
        report[name]={k:measure(sel) for k,sel in dict(all=np.ones(len(a),bool),retail_leads=retail>.5,
                                                        personal_leads=retail<.5).items() if sel.any()}
    REPORT.write_text(json.dumps(dict(method='Pair different bookings without replacement, matching exactly home origin, '
        'recorded cryosleep, positive service identities and leading family. Age may differ by at most eight years; '
        'the Hellinger distance between the five named service shares cannot exceed 0.08. Recorded budgets must '
        'differ by 1.5–4 times. Select by smallest share distance plus age-distance penalty with no outcomes. '
        'Each booking is used once per analysis. The resulting within-pair associations are descriptive; this '
        'comparison does not specify a deployable change.',results=report),indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':run()
