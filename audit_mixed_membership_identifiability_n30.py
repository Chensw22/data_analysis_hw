"""Measure how much independent receipt evidence identifies the inferred types within the remaining errors."""
import json

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES,ROOT,count
from audit_remaining_error_sources_n30 import OUT as SOURCES
from four_tied_releases_n30 import data
from identify_mixed_passenger_membership_n30 import OUT,simplex


def relative(p,q):
    return np.sum(p*(np.log(p.clip(1.e-200))-np.log(q.clip(1.e-200))),axis=1)


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data();n=len(y)
    with np.load(OUT/'geometry.npz') as geo:
        np.testing.assert_array_equal(geo['ids'],ids)
        grid,prior=simplex(True)
        np.testing.assert_allclose(geo['grid_1'],grid)
        joint=geo['posterior_1'];reg=geo['registration_1']
    # Likelihood contributions are conditionally independent across the two field sets.
    # Cancel the registration likelihood to recover the receipt-only posterior.
    logreceipt=np.log(joint)-np.log(reg)+np.log(prior)
    receipt=np.exp(logreceipt-logsumexp(logreceipt,axis=1)[:,None])
    np.testing.assert_allclose(receipt.sum(1),1.)
    recovered=receipt*reg/prior
    np.testing.assert_allclose(recovered/recovered.sum(1,keepdims=True),joint)
    means=[z@grid for z in (reg,receipt,joint)]
    prior=np.broadcast_to(prior,joint.shape)
    entropies=[relative(a,b) for a,b in [(reg,prior),(receipt,prior),(joint,reg)]]
    b=base['random']
    agree=same['random']&same['ordered']&(b==base['ordered'])
    with np.load(SOURCES/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y)]:np.testing.assert_array_equal(z[k],v)
        active=z['still_unrecovered']
    fees=f[FEES].gt(0).to_numpy()
    zero=~fees.any(1)&b
    mixed=fees[:,[0,3,4]].any(1)&fees[:,[1,2]].any(1)&~b
    earth=f.HomePlanet.eq('Earth').to_numpy()&f.CryoSleep.eq(True).to_numpy()
    zones=dict(all=active,zero=active&zero,earth_sleep_zero=active&zero&earth,mixed=active&mixed)
    wrong=y!=b[:n]
    views_agree=means[0].argmax(1)==means[1].argmax(1)
    supported=views_agree&(means[0].max(1)>.5)&(means[1].max(1)>.5)
    evidence={}
    for k,region in zones.items():
        subset=region[:n]
        per_type={}
        for i in range(3):
            flag=subset&(means[2][:n].argmax(1)==i)
            per_type[str(i)]=dict(errors=int((flag&wrong).sum()),correct=int((flag&~wrong).sum()))
        evidence[k]=dict(rows=int(subset.sum()),errors=int((subset&wrong).sum()),by_predominant_type=per_type,
            mean_information_nats=dict(zip(['registration','receipt','extra_receipt_after_registration'],
                [float(a[:n][subset].mean()) for a in entropies],strict=True)),
            same_predominant_type_in_both_views=int((views_agree[:n]&subset).sum()),
            both_views_predict_same_majority_type=int((supported[:n]&subset).sum()))
    repetitions={}
    with np.load(OUT/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('remain',active)]:np.testing.assert_array_equal(z[k],v)
        for tag in [*folds,'30617']:
            scores=z[tag]
            signed=(scores-.5)*np.where(b,-1.,1.)[:,None]
            ordinary,pure,mean,joint,registration=signed.T
            crossing=(joint>0)&(ordinary<=0)
            rules=dict(joint=joint>0,view_support=(joint>0)&supported,mixed_cross=crossing,
                       supported_cross=crossing&supported,pure_cross=(pure>0)&(ordinary<=0),
                       pure_and_mixed_cross=crossing&(pure>0))
            repetitions[tag]={k:agree&v for k,v in rules.items()}
    report=dict(evidence=evidence)
    repeated={k:np.sum([v[k] for v in repetitions.values()],axis=0)>=2 for k in repetitions['random']}
    for tag,plans in {**repetitions,'two_of_three':repeated}.items():
        report[tag]={}
        for k,proposal in plans.items():
            report[tag][k]={name:dict(**count(proposal[:n],region[:n],wrong),test=int((proposal[n:]&region[n:]).sum()))
                            for name,region in zones.items()}
    report['method']=('Posterior information is in nats. Registration contributes six observed fields and receipts contribute '
                      'five service fields. Information conditional on registration is KL(full posterior || registration-only '
                      'posterior). Dominant type is the largest posterior mean mixture fraction; a majority requires greater '
                      'than 1/2. Descriptive type counts use the previously frozen scope and do not select subgroups. '
                      'Correction votes use independent outer outcome fits in two or more of three grouped protocols.')
    (ROOT/'reports/nov23_matched_learning_curve/audit_mixed_membership_identifiability_n30.json').write_text(json.dumps(report,indent=2)+'\n')
    print(evidence,report['two_of_three'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
