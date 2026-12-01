"""Compare class-conditioned receipt ICA with exact-marginal shuffles on held bookings."""
import hashlib
import json
from time import monotonic

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from export_receipt_and_consensus_review_n30 import NAME as FIFTH
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT=ART/'dec01_independent_receipt_components'
REPORT=ROOT/'reports/nov23_matched_learning_curve/independent_receipt_components_d01.json'
GRID=np.linspace(-8,8,161)
CENTERS=(GRID[1:]+GRID[:-1])/2


def reference(f):
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as p:
        ids,y,old,known,later=(p[k] for k in ('ids','y','reference','known','later'))
        four=p['other_common']|p['historical_quiet'];votes=p['votes']
    with np.load(ART/'nov30_replicate_low_confidence_roster_vote/aligned.npz') as p:
        np.testing.assert_array_equal(p['ids'],ids);np.testing.assert_array_equal(p['y'],y)
        consensus=(p['before']&p['votes'].all(0)).any(0)
        np.testing.assert_array_equal(consensus,p['same_family_confirm'])
    with np.load(ART/'nov30_audit_next_primary_candidate/aligned.npz') as p:
        np.testing.assert_array_equal(p['ids'],ids);np.testing.assert_array_equal(p['parent'],old)
        disputed=p['occurrence_control_real_disputes_both_reconfirm']
    assert not (disputed&consensus).any()
    changed=consensus|disputed;b=old^changed
    release=json.loads((ROOT/'reports'/FIFTH/'followup_result.json').read_text())
    assert release['ref']=='59142971' and release['score']==.82534
    csv=ART/FIFTH/'submission.csv'
    actual=pd.read_csv(csv)
    official=json.loads((ROOT/'reports/nov23_matched_learning_curve/official_submissions_2026-11-30.json').read_text())
    entry=next(v for v in official['submissions'] if v['ref']=='59142971')
    assert hashlib.sha256(csv.read_bytes()).hexdigest()==entry['sha256']
    np.testing.assert_array_equal(actual.PassengerId,ids[len(y):])
    np.testing.assert_array_equal(actual.Transported,b[len(y):])
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    five=four&~changed
    # The archived bits oppose the fourth release; an absolute vote against
    # the fifth is complemented exactly where those references differ.
    nine=~((votes^changed[None,:,None]).sum(0)>=2).any(1)
    old_core=four&~(votes.sum(0)>=2).any(1)
    np.testing.assert_array_equal(nine&five,old_core&~changed)
    return ids,y,b,known,later,five,nine,changed


def gaussianize(a,z):
    train=np.empty_like(a);test=np.empty_like(z)
    for j in range(a.shape[1]):
        source=np.sort(a[:,j])
        for src,out in [(a,train),(z,test)]:
            low=np.searchsorted(source,src[:,j],'left');high=np.searchsorted(source,src[:,j],'right')
            out[:,j]=ndtri((.5+(low+high)/2)/(1+len(source)))
    return train,test


def independent_density(a,q):
    # Explicit 12% Gaussian tails stabilise projected high-leverage queries.
    result=np.zeros(len(q))
    for j in range(a.shape[1]):
        empirical=gaussian_filter1d(np.histogram(a[:,j],bins=GRID)[0].astype(float),2.7)
        empirical/=max(1,empirical.sum())*(GRID[1]-GRID[0])
        density=np.interp(q[:,j],CENTERS,empirical,left=0.,right=0.)
        mean=a[:,j].mean();sd=max(.3,a[:,j].std())
        normal=np.exp(-.5*((q[:,j]-mean)/sd)**2)/(np.sqrt(2*np.pi)*sd)
        result+=np.log((.88*density+.12*normal).clip(1e-20))
    return result


def estimate(a,q,ind):
    width=a.shape[1]
    center=a.mean(0);delta=a-center
    cov=delta.T@delta/len(a)
    cov=.96*cov+.04*np.eye(width)
    lam,rotation=np.linalg.eigh(cov)
    whiten=rotation/np.sqrt(lam)
    tr=delta@whiten;z=(q-center)@whiten
    jac=-.5*np.log(lam).sum()
    gaussian=jac-.5*(np.square(z).sum(1)+width*np.log(2*np.pi))
    # Fourth-order blind identification (FOBI) diagonalises a kurtosis matrix
    # after whitening. Its nonlinear univariate component laws differ from a Gaussian copula.
    _,basis=np.linalg.eigh((tr*(tr**2).sum(1)[:,None]).T@tr/len(tr))
    component=jac+independent_density(tr@basis,z@basis)
    alpha=len(a)/(len(a)+80.)
    return [np.logaddexp(np.log1p(-alpha)+ind,np.log(alpha)+v) for v in (gaussian,component)]


def shuffle_columns(a,group,origin,rng):
    all_rows=np.arange(len(a))
    out=a.copy()
    shuffled=0
    for label in np.unique(origin):
        ix=all_rows[origin==label]
        _,sizes=np.unique(group[ix],return_counts=True);width=sizes.max()
        if 2*width>len(ix):continue
        for j in range(a.shape[1]):
            order=rng.permutation(np.unique(group[ix]))
            group_rank=np.argsort(order)[np.searchsorted(np.sort(order),group[ix])]
            ranked=ix[np.argsort(group_rank,kind='stable')]
            source=np.roll(ranked,int(rng.integers(width,len(ranked)-width+1)))
            assert (group[ranked]!=group[source]).all()
            out[ranked,j]=a[source,j]
        shuffled+=len(ix)
    np.testing.assert_array_equal(np.sort(out,axis=0),np.sort(a,axis=0))
    return out,shuffled


def densities(amount,patterns,g,origin,y,t,q):
    score=np.zeros((len(q),4,2));used=np.zeros(len(q),bool);shuffled=0;support=0
    for face in np.unique(patterns[q]):
        dims=np.flatnonzero((face & (1<<np.arange(amount.shape[1])))!=0)
        if len(dims)<2:continue
        tr=t[patterns[t]==face];idx=np.flatnonzero(patterns[q]==face)
        if min(np.bincount(y[tr].astype(int),minlength=2))<22:continue
        a,z=gaussianize(amount[np.ix_(tr,dims)],amount[np.ix_(q[idx],dims)])
        used[idx]=True
        for side in (0,1):
            flag=y[tr]==side;b=a[flag]
            ind=independent_density(b,z)
            gauss,component=estimate(b,z,ind)
            s,changed=shuffle_columns(b,g[tr][flag],origin[tr][flag],np.random.default_rng(114901+face*2+side))
            _,placebo=estimate(s,z,ind)
            score[idx,:,side]=np.column_stack([ind,gauss,component,placebo])
            shuffled+=changed;support+=len(b)
    return score,used,shuffled/max(1,support)


def fit(x,full,amount,face,families,family_face,g,origin,y,t,q):
    assert not np.isin(g[t],g[q]).any()
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    direct=tree().fit(full[t],y[t]).predict(full[q],raw_score=True)
    blocks=[];support=[];frac=[];dens=[]
    for a,f in [(amount,face),(families,family_face)]:
        ll,m,r=densities(a,f,g,origin,y,t,q)
        blocks.append(prior[:,None]+(ll[:,:,1]-ll[:,:,0]))
        support.append(m);frac.append(r);dens.append(ll)
    return np.c_[prior,direct,*blocks],np.column_stack(support),np.stack(dens,axis=1),frac


def rules(s,ok,b):
    p,raw,ind,ga,ica,sham,fi,fg,fc,fs=(s*np.where(b,-1,1)[:,None]).T
    signal=ok[:,0]&(ica>0)
    pair=ok.all(1)&(ica>0)&(fc>0)
    return {k:v for k,v in dict(
        direct=ok.any(1)&(raw>0),marginal=ok[:,0]&(ind>0),gaussian=ok[:,0]&(ga>0),
        components=signal,shuffled=ok[:,0]&(sham>0),family_component=ok[:,1]&(fc>0),
        both=pair,unique_component=signal&(ga<=0)&(sham<=0)&(ind<=0),
        gain_over_shuffle=pair&(ica>sham)&(fc>fs)&((sham<=0)|(fs<=0)),
        higher_order=pair&(ica>ga)&(fc>fg)&((ga<=0)|(fg<=0)),
        direct_confirmation=signal&(raw>0)&(ica>ga)&(ica>sham)&((ga<=0)|(sham<=0)),
    ).items()}


def run():
    start=monotonic()
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/s) for s in ('train.csv','test.csv')],ignore_index=True)
    ids,y,b,known,later,five,nine,changed=reference(f);n=len(y)
    idx=pd.Index(ids);g=f.PassengerId.str[:4].to_numpy();origin=f.HomePlanet.fillna('?').to_numpy(str)
    reg,bills,berth,party=matrices(f);fees=f[FEES].to_numpy()
    num=np.nan_to_num(fees);amount=np.log1p(num);paid=num.max(1)>0
    face=(num>0)@(1<<np.arange(5))
    families=np.log1p(np.column_stack([num[:,[1,2]].sum(1),num[:,[0,3,4]].sum(1)]))
    family_face=(families>0)@(1<<np.arange(2))
    x=np.c_[reg,berth,party,num>0,np.isnan(fees)]
    full=np.c_[x,bills];scope=five&nine
    regions=dict(all=np.ones(len(ids),bool),five_agree=five,nine_unopposed=scope,
                 nine_paid=scope&paid,nine_paid_negative=scope&paid&~b,nine_paid_positive=scope&paid&b,
                 nine_mixed_negative=scope&(family_face==3)&~b,previously_changed=changed,outside=~scope)
    wrong=y!=b[:n]
    inventory={k:dict(labelled=int((v[:n]&known).sum()),errors=int((v[:n]&known&wrong).sum()),
                      correct=int((v[:n]&known&~wrong).sum()),test=int(v[n:].sum())) for k,v in regions.items()}
    def summary(v):
        return {k:dict(**count(v[:n],m[:n]&known,wrong),later=count(v[:n],m[:n]&later,wrong),
                       test=int((v[n:]&m[n:]).sum())) for k,m in regions.items()}
    OUT.mkdir(exist_ok=True)
    votes,results,diagnostics={},{},{}
    for tag in ('random','ordered','extra'):
        scores=np.full((len(ids),10),np.nan);ok=np.zeros((len(ids),2),bool)
        den=np.full((len(ids),2,4,2),np.nan);rnd=[]
        for k in range(8):
            with np.load(SPLITS/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids']);np.testing.assert_array_equal(z['labels'],y[t])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any() and np.isnan(scores[q]).all()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                score,valid,density,fract=fit(x,full,amount,face,families,family_face,g,origin,y,t,q)
                np.savez_compressed(path,t=t,y=y[t],ids=ids[q],scores=score,valid=valid,density=density,shuffled=fract)
            with np.load(path) as z:
                for key,v in [('t',t),('y',y[t]),('ids',ids[q])]:np.testing.assert_array_equal(z[key],v)
                scores[q],ok[q],den[q]=z['scores'],z['valid'],z['density']
                rnd.append(z['shuffled'])
        assert np.isfinite(scores).all() and np.isfinite(den).all()
        votes[tag]=rules(scores,ok,b);results[tag]={k:summary(v) for k,v in votes[tag].items()}
        metrics={}
        for d,view in enumerate(('facilities','family')):
            i=np.flatnonzero(known&ok[:n,d])
            ll=den[i,d,:,y[i].astype(int)]
            assert ll.shape==(len(i),4)
            metrics[view]=dict(valid_train=len(i),valid_test=int(ok[n:,d].sum()),
                               mean_joint_minus_independent=(ll[:,2]-ll[:,0]).mean(),
                               mean_joint_minus_gaussian=(ll[:,2]-ll[:,1]).mean(),
                               mean_joint_minus_shuffled=(ll[:,2]-ll[:,3]).mean(),
                               shuffled_fraction=float(np.mean(rnd,axis=0)[d]))
        diagnostics[tag]=metrics
        print(tag,results[tag]['components']['nine_paid_negative'],flush=True)
    repeated={}
    for k in votes['random']:
        ballot=np.stack([v[k] for v in votes.values()]).sum(0)
        for m in (2,3):repeated[f'{m}_{k}']=ballot>=m
    results['replicated']={k:summary(v) for k,v in repeated.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,scope=scope,**repeated)
    REPORT.write_text(json.dumps(dict(parent='59142971',inventory=inventory,diagnostics=diagnostics,results=results,
        method='Replay the fifth scored 82.534% file. Within each exact positive-service basket, map positive '
        'amounts to pooled training empirical normal quantiles. For each class separately, shrink-whiten the '
        'covariance, diagonalise the fourth-moment matrix (FOBI) and estimate non-Gaussian projected densities. '
        'Compare to independent univariate margins, the full Gaussian covariance, and an identical component '
        'fit after independently shuffling every service between different training bookings in the same '
        'origin, basket and outcome. Each shuffled marginal is exactly unchanged. Repeat with two family totals. '
        'Faces with fewer than 22 observations from either class abstain, as do receipts lacking two positive '
        'dimensions. The common-error cohort requires five-release agreement and no repeated objection from '
        'the nine archived models when rebased against the fifth reference. Three whole-order allocations reuse '
        'local labels. Test counts are coverage, not proof of accuracy.',elapsed_seconds=monotonic()-start),
        indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
