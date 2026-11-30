"""Estimate a correlation-adjusted direction from easy bookings, then test it on held orders."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import source
from dissent_likelihood_transfer_n27 import splits
from route_consensus_age_receipt_n30 import NAME as THIRD
from three_tied_releases_n30 import data
from verify_missing_age_distribution_n29 import NAME as AGE, edit as age_edit

REPORT=ROOT/'reports/nov23_matched_learning_curve/independent_error_covariance_n30.json'
PRIMARY='new_from_covariance'


def parents(frame, ids, y, first, agreed):
    age=frame.Age.isna().to_numpy()
    n=len(y)
    official=[source(k,frame.iloc[n:])[1] for k in (AGE,THIRD)]
    reference={}
    with np.load(ART/'nov29_marginalize_missing_registration/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag,b in first.items():
            af=age_edit(z[tag],z['missing'],b)
            assert not (af & ~age).any()
            tf=~agreed[tag]&~age
            assert np.array_equal(af|tf,~agreed[tag])
            family={'cabin':b,'missing_age':b^af,'age_receipt':b^tf}
            for vec,official_label in zip(list(family.values())[1:],official):
                np.testing.assert_array_equal(vec[n:],official_label)
            reference[tag]=family
    return reference


def architecture_logits(ids,y,fold):
    with np.load(ART/'nov26_latent_passenger_difficulty/panel.npz') as z:
        for key,val in [('passenger',ids),('y',y),('fold',fold)]:
            np.testing.assert_array_equal(z[key],val)
        sources=['bill_regime_tree','class_neighborhood_mass','fixed_bill_margins','maxout',
                 'companion_transition','Mitra','TabICL fare','Nori fare']
        idx=[z['names'].tolist().index(name) for name in sources]
        x=logit(z['scores'][:,idx].clip(.007,.993))
    return x,sources


def correlations(x,y,easy):
    out={}
    for label in (False,True):
        group=x[:len(y)][easy&(y==label)]
        matrix=np.corrcoef(group.T)
        pairs=matrix[np.triu_indices_from(matrix,k=1)]
        out[str(label)]=dict(passengers=len(group),median_pair=float(np.median(pairs)),matrix=matrix.tolist())
    return out


def prototypes(x, y, t, cell, easy, q):
    # Reliable labeled prototypes define the observed between-outcome contrast; the covariance
    # is only within outcome. Broad error-region labels never affect this measurement.
    t=t[easy[t]]
    def fit(rows,lab):
        subset=rows[y[rows]==lab]
        return x[subset]
    global_groups=[fit(t,c) for c in [False,True]]
    assert min(map(len,global_groups))>=10
    mu=np.stack([m.mean(0) for m in global_groups])
    centered=np.concatenate([m-center for m,center in zip(global_groups,mu)])
    pooled=centered.T@centered/len(centered)
    ans=np.zeros((len(q),3))
    for v in np.unique(cell[q]):
        means=[]
        sums=np.zeros_like(pooled)
        num=0
        trained=t[cell[t]==v]
        for c in range(2):
            vals=fit(trained,c)
            mean=(vals.sum(0)+25*mu[c])/(len(vals)+25)
            means.append(mean)
            if len(vals):
                residual=vals-mean
                sums+=residual.T@residual
                num+=len(vals)
        means=np.stack(means)
        sigma=(sums+50*pooled)/(num+50)
        diagonal=np.diag(np.diag(sigma)+.02)
        # Keep a fixed diagonal component when similar backbones make the estimated
        # precision matrix ill-conditioned.
        shrink=.70*sigma+.30*diagonal+.02*np.eye(x.shape[1])
        effect=means[1]-means[0]
        directions=[np.ones(x.shape[1]),effect/np.diag(diagonal),np.linalg.solve(shrink,effect)]
        h=(cell[q]==v)
        for j,w in enumerate(directions):
            # All options assign the two training prototypes scores -1 and +1.
            ans[h,j]=2*((x[q[h]]-means.mean(0))@w)/max(float(effect@w),.02)
    return ans


def calibrated(b,conf,position,bank,query,labels):
    cols=[]
    for j in range(3):
        opposed=position[:,j]*np.where(b,-1.,1.)
        xx=np.c_[conf,b,opposed,opposed*b]
        model=LogisticRegression(C=.35,solver='lbfgs').fit(xx[bank],b[bank]!=labels[bank])
        cols.append(model.decision_function(xx[query]))
    return np.column_stack(cols)


def nested(x,cell,easy,y,groups,fold,known,parents,conf,mode):
    # All base scores in a local bank exclude this same entire foundation fold.
    # Prototype orders, readout-calibration orders, and evaluation orders are disjoint.
    n=len(y)
    parts=splits(groups[:n],fold,'random' if mode=='random' else 'contiguous')
    preds={k:np.full((len(groups),3),np.nan) for k in parents}
    rng=np.random.default_rng(301591)
    test_orders=np.unique(groups[n:])
    jt=dict(zip(test_orders,rng.integers(0,32,size=len(test_orders))))
    assignments=np.array([jt[g] for g in groups[n:]])
    for k in range(8):
        for h in range(4):
            q=np.r_[np.flatnonzero((fold==k)&(parts==h)),n+np.flatnonzero(assignments==4*k+h)]
            sm={key:np.zeros((len(q),3)) for key in parents}
            for offset in [1,2,3]:
                c=(h+offset)%4
                kk=(fold==k)&known
                cal=np.flatnonzero(kk&(parts==c))
                t=np.flatnonzero(kk&(parts!=h)&(parts!=c))
                assert not np.isin(groups[t],groups[np.r_[q,cal]]).any()
                assert not np.isin(groups[cal],groups[q]).any()
                ix=np.r_[cal,q]
                pos=prototypes(x,y,t,cell,easy,ix)
                for key,b in parents.items():
                    local_y=np.r_[y[cal],np.zeros(len(q),bool)]
                    sm[key]+=calibrated(b[ix],conf[ix],pos,np.arange(len(cal)),np.arange(len(cal),len(ix)),local_y)
            for key in parents:
                preds[key][q]=sm[key]/3
    assert all(np.isfinite(s).all() for s in preds.values())
    return preds


def run():
    frame,y,g,ids,folds,conf,first,masks,solo,same=data()
    n=len(y)
    parent=parents(frame,ids,y,first,same)
    x,names=architecture_logits(ids,y,folds['random'])
    base_median=np.median(x,axis=1)
    easy=(np.abs(base_median[:n])>logit(.75))&((base_median[:n]>=0)==y)
    charges=frame[FEES].fillna(0).to_numpy()
    largest=charges.argmax(1)
    positive=charges.max(1)>0
    personal=positive & np.isin(largest,[0,3,4])
    high=personal & (charges.max(1)>=1000)
    regime=np.select([~positive,high,personal],[0,1,2],default=3)
    cell=regime*2+solo
    test_hard=test_consensus(frame,y,ids)
    all_rows={}
    stability={}
    for tag in ('random','ordered'):
        known=masks[tag]['all']
        soft=nested(x,cell,easy,y,frame.PassengerId.str[:4].to_numpy(),folds['random'],known,parent[tag],conf,tag)
        record={}
        for name,p in parent[tag].items():
            bad=p[:n]!=y
            hard=np.r_[masks[tag]['hard']&same[tag][:n],test_hard&same[tag][n:]]
            scopes={'all':known,'new_orders':masks[tag]['new_orders'],'three_agree':known&same[tag][:n],
                    'historic_consensus':hard[:n],'high_personal':known&high[:n],
                    'consensus_high_personal':hard[:n]&high[:n]}
            equal,diagonal,full=soft[name].T>0
            flags={'equal_direct':equal,'diagonal_direct':diagonal,'covariance_direct':full,
                   PRIMARY:full&~diagonal&~equal,'covariance_only_in_consensus':full&hard,
                   'covariance_only_high_personal':full&high}
            rows={}
            for key,a in flags.items():
                row={s:[int((a[:n]&m&bad).sum()),int((a[:n]&m&~bad).sum())] for s,m in scopes.items()}
                row['test']=int(a[n:].sum())
                row['test_three_agree']=int((a[n:]&same[tag][n:]).sum())
                rows[key]=row
                stability.setdefault((name,key),[]).append(a.copy())
            record[name]=rows
        all_rows[tag]=record
        print(tag,record['cabin'][PRIMARY],flush=True)
    joint={}
    for (name,key),pair in stability.items():
        flag=pair[0]&pair[1]&same['random']&same['ordered']
        bad=parent['random'][name][:n]!=y
        known=masks['random']['all']&masks['ordered']['all']&(parent['random'][name][:n]==parent['ordered'][name][:n])
        def cnt(m):
            return [int((m&flag[:n]&bad).sum()),int((m&flag[:n]&~bad).sum())]
        joint.setdefault(name,{})[key]=dict(all=cnt(known),new_orders=cnt(known&masks['random']['new_orders']),
            earlier_consensus=cnt(known&masks['random']['hard']&masks['ordered']['hard']),
            high_personal=cnt(known&high[:n]),test=int(flag[n:].sum()))
    report=dict(three_public_scores={'cabin':'59109605','missing_age':'59110280','age_receipt':'59112114'},
        prior_experiments='Existing class/error likelihood work learned full covariance on errors too. Here all geometry is estimated exclusively on easy and correctly classified travelers; only a separate calibration set supplies error labels to its one-dimensional readout.',
        source_models=names,easy_sample_correlation=correlations(x,y,easy),primary=PRIMARY,prototypes=int(easy.sum()),protocol='Complete original outer booking fold excluded by every underlying opinion. Within it, use two quarters of bookings for prototypes, a disjoint quarter for calibration, and the fourth quarter for evaluation. Rotate the calibration group three ways. Repeat ordering the inner bookings randomly and sequentially. Test is assigned in advance to equally structured banks. Historical base model fits are fixed across the two protocols.',
        controls='All three positions use the same positive and negative prototype centers, same easy orders (median predicts actual outcome with >=75% confidence), and same known contexts (no positive bill, dominant high or lower personal service bill, or retail-dominant, by solo status). Covariance estimated within outcome is compared to diagonal weighting and equal weighting, with the same regularized readout. Direct corrections use a risk probability >=0.5, without requiring the source models to cross 0.5.',
        limitations='Two validations reuse passengers and labels, and the archives played a role in development of the incumbents. All pair counts are [fixed,harmed]. High personal means RoomService, Spa or VRDeck is largest and at least 1000. Final intersection requires all three releases agreeing in both protocols.',
        results=all_rows,repeat_in_all_three=joint,repeat_definition='Each entry is one readout evaluated on its named parent; edits must repeat across two orderings and occur on passengers for whom all three incumbents agree.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
