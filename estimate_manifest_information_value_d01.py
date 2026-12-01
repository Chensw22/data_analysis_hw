"""Estimate missing-information and finite-support uncertainty on nested, disjoint booking samples."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_new_error_coverage_d01 import OUT as COVERAGE
from five_scored_releases_d01 import load

OUT=ART/'dec01_estimate_manifest_information_value'
REPORT=ROOT/'reports/nov23_matched_learning_curve/estimate_manifest_information_value_d01.json'
TAGS=('random_72673','random_75223','contiguous')


def raw_manifest(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    source={**{k:frame[k] for k in ('HomePlanet','Destination','CryoSleep','VIP')},
            'deck':cabin[0],'side':cabin[2]}
    blocks=[]; layout=[]; missing=[]
    for name,s in source.items():
        observed=s.notna().to_numpy()
        matrix=pd.get_dummies(s.astype('string'),dtype=float).to_numpy(copy=True)
        matrix[~observed]=np.nan
        blocks.append(matrix);layout.append(('category',matrix.shape[1]))
        if name!='side': missing.append(~observed)
    for name,s,scale in [('Age',frame.Age,1.),('berth',pd.to_numeric(cabin[1]),1.)]:
        blocks.append(s.to_numpy(float)[:,None]/scale);layout.append(('value',1))
        if name=='Age': missing.append(s.isna().to_numpy())
    for name in FEES:
        raw=frame[name].to_numpy(float)
        arr=np.c_[(raw>0).astype(float),np.log1p(raw)]
        arr[~np.isfinite(raw)]=np.nan
        blocks.append(arr);layout.append(('amount',2));missing.append(~np.isfinite(raw))
    return np.column_stack(blocks),layout,np.column_stack(missing)


def factor(matrix):
    return cho_factor(matrix,lower=True,check_finite=False)


def normal_parameters(x):
    center=np.nanmean(x,axis=0);sd=np.nanstd(x,axis=0).clip(.15)
    z=(x-center)/sd
    good=np.isfinite(z).astype(float);zero=np.nan_to_num(z)
    cov=zero.T@zero/np.maximum(good.T@good,1)
    # Pairwise missing-data covariance may be indefinite. Shrink and project once.
    eig,vec=np.linalg.eigh((cov+cov.T)/2)
    cov=((vec*np.maximum(eig,.05))@vec.T)*.92+.08*np.eye(z.shape[1])
    return center,sd,cov


def complete(x,params,layout,draws,rng):
    center,sd,cov=params
    z=(x-center)/sd
    filled=np.broadcast_to(z,(draws,*z.shape)).copy()
    patterns,inverse=np.unique(np.isnan(z),axis=0,return_inverse=True)
    for i,holes in enumerate(patterns):
        if not holes.any():continue
        row=np.flatnonzero(inverse==i);seen=~holes
        cross=cov[np.ix_(seen,holes)]
        regression=cho_solve(factor(cov[np.ix_(seen,seen)]),cross,check_finite=False)
        mean=z[np.ix_(row,seen)]@regression
        cond=cov[np.ix_(holes,holes)]-cross.T@regression
        perturbation=rng.normal(size=(draws,len(row),holes.sum()))@np.linalg.cholesky(cond).T
        filled[:,row[:,None],np.flatnonzero(holes)]=mean+perturbation
    # Project sampled categories, indicators and receipts onto valid fields.
    # Exact observed amounts and categorical flags are kept as recorded.
    raw=filled*sd+center
    j=0
    for kind,w in layout:
        subset=raw[:,:,j:j+w]
        if kind=='category':
            codes=subset.argmax(2)
            subset[:]=np.eye(w)[codes]
        if kind=='amount':
            positive=subset[:,:,0]>.5
            subset[:,:,0]=positive
            subset[:,:,1]=np.where(positive,np.maximum(0,subset[:,:,1]),0)
        if kind=='value': np.maximum(subset,0,out=subset)
        j+=w
    return ((raw-center)/sd).clip(-6,6)


def basis(x,freq,phase):
    projected=(x@freq+phase)
    return np.concatenate((x*.35, np.cos(projected)*.25, np.sin(projected)*.25),axis=-1)


def entropy(p):
    p=p.clip(1e-9,1-1e-9)
    return -xlogy(p,p)-xlogy(1-p,1-p)


def assess(donor_x,donor_y,query_x,layout,seed):
    params=normal_parameters(donor_x);rng=np.random.default_rng(seed)
    dim=donor_x.shape[1];freq=rng.normal(size=(dim,48))/np.sqrt(dim);phase=rng.uniform(0,2*np.pi,size=48)
    # Multiple donor imputations account for training-record missingness. Their weights sum to one per person.
    copies=4
    train=basis(complete(donor_x,params,layout,copies,rng),freq,phase).reshape(copies*len(donor_x),-1)
    fit=LogisticRegression(C=1,max_iter=300,solver='lbfgs').fit(train,np.tile(donor_y,copies),
            sample_weight=np.full(len(train),1/copies))
    p=fit.predict_proba(train)[:,1]
    # Penalized design support and logistic Fisher information share the same kernel coordinates.
    # The ratio differentiates rare input directions from common but outcome-uninformative directions.
    eye=np.eye(train.shape[1]);unweighted=factor(eye+train.T@train/copies)
    info=factor(eye+(train.T*(p*(1-p)))@train/copies)
    chunks=[]
    for start in range(0,len(query_x),256):
        x=query_x[start:start+256]
        z=basis(complete(x,params,layout,12,rng),freq,phase)
        prob=expit(z@fit.coef_[0]+fit.intercept_[0])
        m=prob.mean(0)
        zflat=z.reshape(-1,z.shape[-1])
        support=(zflat*cho_solve(unweighted,zflat.T,check_finite=False).T).sum(1).reshape(prob.shape).mean(0)
        uncertainty=(zflat*cho_solve(info,zflat.T,check_finite=False).T).sum(1).reshape(prob.shape).mean(0)
        missing_value=np.maximum(0,entropy(m)-entropy(prob).mean(0))
        chunks.append(np.column_stack((m,missing_value,np.log1p(100*support),
             np.log1p(100*uncertainty),np.log(np.maximum(uncertainty,1e-10)/np.maximum(support,1e-10)))))
    return np.vstack(chunks)


def matched_placebo(values,parent,paid,missing,margin,prob,seed):
    # Transplant the complete vector together among records having similar basic risk.
    keys=pd.DataFrame(dict(parent=parent,paid=paid,missing=np.minimum(2,missing),
      margin=np.digitize(margin,[.5,1.5]),model=np.digitize(prob,[.3,.6])))
    rng=np.random.default_rng(seed);ans=values.copy();moved=0
    for loc in keys.groupby(list(keys)).indices.values():
        if len(loc)>1:
            perm=rng.permutation(loc);ans[perm]=values[np.roll(perm,1)];moved+=len(loc)
    return ans,moved


def run():
    ids,y,parent,known,later,five,hard=load();n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    raw,layout,mask=raw_manifest(frame)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    with np.load(COVERAGE/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);remaining=hard&~z['stable'].any(1)
    with np.load(ART/'dec01_learn_exceptions_in_high_risk_orders/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);high=z['risk_scope']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);margin=z['conf']
    err=y!=parent[:n];early=known&~later
    assert (err&known&remaining[:n]).sum()==593 and (err&known&high[:n]).sum()==176
    assert not (high&~remaining).any()
    order=np.array([s[:4] for s in ids]);missing=mask.sum(1)
    designs=['proxy_and_missing','plus_manifest_probability','plus_conditional_information','matched_shuffled_information']
    OUT.mkdir(exist_ok=True)
    steps={};all_scores=[];all_evidence=[]
    for j,tag in enumerate(TAGS):
        if tag=='contiguous':
            groups,inv=np.unique(order,return_inverse=True);fold=np.minimum(4,5*inv//len(groups))
        else: fold=allocation(order,'manifest-evidence-'+tag,5)
        inner=allocation(order,'manifest-donor-'+tag,3)
        pred=np.full((len(ids),4),np.nan);evidence=np.full((len(ids),5),np.nan)
        for k in range(5):
            # Early orders are split between fitting raw probability/sparsity and fitting parent-error calibration.
            # No later label trains either stage. Exclude every query booking from both stages.
            outer=early&(fold[:n]!=k)
            t=np.flatnonzero(outer&(inner[:n]!=0));cal=np.flatnonzero(outer&(inner[:n]==0));query=np.flatnonzero(fold==k)
            assert not np.isin(order[t],order[cal]).any() and not np.isin(order[query],order[np.r_[t,cal]]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.is_file():
                combined=np.r_[cal,query]
                diagnostic=assess(raw[t],y[t],raw[combined],layout,53101+100*j+k)
                risk=np.where(parent[combined],1-diagnostic[:,0],diagnostic[:,0])
                basics=np.c_[margin[combined].clip(0,7),np.log1p(margin[combined]),parent[combined],paid[combined],
                    mask[combined],missing[combined],np.log1p(missing[combined])]
                base=np.c_[basics,logit(risk.clip(.001,.999)),risk-.5]
                values=diagnostic[:,1:]
                fake=np.empty_like(values);moved=0
                for take in [np.arange(len(cal)),np.arange(len(cal),len(combined))]:
                    z=combined[take]
                    fake[take],num=matched_placebo(values[take],parent[z],paid[z],missing[z],margin[z],risk[take],5131+k)
                    moved+=num
                def info(v):
                    # Fixed interactions let sparse records adjust the strength of the direct challenger and the proxy.
                    return np.c_[base,v,v*(risk-.5)[:,None],v*np.log1p(margin[combined,None])]
                out=[]
                for x in (basics,base,info(values),info(fake)):
                    scale=StandardScaler().fit(x[:len(cal)])
                    norm=scale.transform(x).clip(-7,7)
                    model=LogisticRegression(C=.1,solver='lbfgs',max_iter=300).fit(norm[:len(cal)],err[cal])
                    out.append(model.predict_proba(norm[len(cal):])[:,1])
                np.savez_compressed(path,ids=ids[query],t=t,labels=y[t],cal=cal,errors=err[cal],
                                    score=np.stack(out,axis=1),evidence=diagnostic[len(cal):],moved=moved,total=len(combined))
            with np.load(path) as z:
                for key,expected in [('ids',ids[query]),('t',t),('labels',y[t]),('cal',cal),('errors',err[cal])]:
                    np.testing.assert_array_equal(z[key],expected)
                pred[query]=z['score'];evidence[query]=z['evidence']
        assert np.isfinite(pred).all() and np.isfinite(evidence).all()
        # Complete records have no sampling variability between their twelve completions.
        assert np.max(evidence[missing==0,1])<1e-10
        all_scores.append(pred);all_evidence.append(evidence)
        print(tag,'done',flush=True)
    scores=np.stack(all_scores);evidence=np.stack(all_evidence)
    scopes=dict(all=np.ones(len(ids),bool),five_agree=five,still_593=remaining,high_176=high)
    def summary(changes):
        out={}
        for name,area in scopes.items():
            out[name]={k:count(changes[:n],area[:n]&m,err) for k,m in [('all',known),('early',early),('later',later)]}
            out[name]['test']=int((changes[n:]&area[n:]).sum())
        return out
    def plans(p):
        return {**{d:p[:,i]>.5 for i,d in enumerate(designs)},
                'information_alone_crosses':(p[:,2]>.5)&(p[:,1]<=.5)&(p[:,3]<=.5),
                'shuffled_alone_crosses':(p[:,3]>.5)&(p[:,1]<=.5)&(p[:,2]<=.5)}
    records={tag:plans(v) for tag,v in zip(TAGS,scores)}
    majority={key:np.stack([v[key] for v in records.values()]).sum(0)>=2 for key in records[TAGS[0]]}
    avg=scores.mean(0)
    for name,area in scopes.items():
        steps[name]={}
        for split,rows in [('all',known),('later',later)]:
            cut=rows&area[:n]
            stats={}
            for i,d in enumerate(designs):
                prob=avg[:n,i][cut];target=err[cut];stats[d]=dict(log_loss=float(log_loss(target,prob)),
                   brier=float(brier_score_loss(target,prob)),auc=float(roc_auc_score(target,prob)))
            steps[name][split]=stats
    inventory={s:dict(labelled=int((known&a[:n]).sum()),errors=int((known&a[:n]&err).sum()),
                     otherwise_correct=int((known&a[:n]&~err).sum()),test=int(a[n:].sum()),
                     missing_any=int((known&a[:n]&(missing[:n]>0)).sum()),
                     errors_with_missing_fields=int((known&a[:n]&err&(missing[:n]>0)).sum()),
                     errors_with_complete_fields=int((known&a[:n]&err&(missing[:n]==0)).sum())) for s,a in scopes.items()}
    dist={}
    for lab,rows in [('complete',missing==0),('at_least_one_missing',missing>0)]:
        chosen=rows[:n]&known
        dist[lab]={name:np.quantile(evidence.mean(0)[:n,k][chosen],[.1,.5,.9]).tolist() for k,name in
                   [(1,'potential_missing_information_nats'),(2,'log_design_leverage'),(3,'log_fisher_variance')]}
    shuffled=[]
    for tag in TAGS:
        for k in range(5):
            with np.load(OUT/f'{tag}_{k}.npz') as z:shuffled.append(float(z['moved']/z['total']))
    result=dict(parent='59142971',inventory=inventory,information_summary=dist,
        placebo_rotated_fraction_range=[min(shuffled),max(shuffled)],
        per_partition={tag:{k:summary(v) for k,v in plan.items()} for tag,plan in records.items()},
        majority={k:summary(v) for k,v in majority.items()},probabilistic_metrics=steps,
        method='For each random or contiguous whole-order outer holdout, use two thirds of the remaining early bookings '
        'to estimate regularized observed-pair covariance and sample 12 possible completions of mixed raw manifest fields. '
        'Train a random-Fourier logistic outcome model on four training completion draws per person. Calculate the gap '
        'between entropy of the averaged probability and average entropy, representing model-implied information about transport '
        'that resolving actual missing fields would provide. Estimate finite fitted support using ridge design leverage and '
        'logistic Fisher variance. Use a separate earlier set of bookings to calibrate error risk for the fifth parent. '
        'Compare identical calibration with intact diagnostics versus rotating all diagnostics within parent direction, paid '
        'status, missing count, parent margin band and challenger risk band. Later labels never train the estimates. Historical '
        'parent and remaining cohorts were built with previously studied labels. The Gaussian completion model and local '
        'Fisher approximation estimate uncertainty under assumptions and do not identify the actual missing values.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,known=known,later=later,remaining=remaining,
                        high=high,scores=scores,evidence=evidence,**majority)
    print(result['majority']['information_alone_crosses'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
