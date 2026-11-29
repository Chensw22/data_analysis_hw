"""Learn source reliability for class-linked passenger types from four manifest views."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from coupled_service_champion_n29 import ART, ROOT, data
from paired_view_interactions_n28 import matrices

OUT = ART / 'nov29_supervised_view_type_reliability'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/supervised_view_type_reliability.json'
TYPE = np.repeat([0,1], 3)
PRIMARY = 'two_fits_and_increment'


def prepare(views, rows):
    return [np.ascontiguousarray(np.clip((x-x[rows].mean(0))/x[rows].std(0).clip(.30),-5,5))
            for x in views]


def probability_loss(z, labels):
    # Conditional log loss integrates over all three latent types compatible with the outcome.
    masked = np.where(labels[:,None]==TYPE[None,:], z, -np.inf)
    loss = np.sum(logsumexp(z,axis=1)-logsumexp(masked,axis=1))
    return loss, softmax(z,axis=1)-softmax(masked,axis=1)


def classifier(views, y, train, query):
    # Shared latent type index binds the four evidence sources. The outcome is only a binary
    # supervision signal, with no externally assigned label for the three subtypes in each class.
    xs = prepare(views, train)
    widths = [1]+[x.shape[1] for x in xs]
    cuts = np.cumsum(widths)[:-1]
    design = [np.ones((len(train),1)),*[x[train] for x in xs]]
    joined = np.column_stack(design)
    ntypes = len(TYPE)
    width = joined.shape[1]
    rng = np.random.default_rng(29297)
    start = rng.normal(0,.25,(width,ntypes))
    def objective(flat):
        w = flat.reshape(width,ntypes)
        loss, jac = probability_loss(joined@w, y[train])
        penalty = 8.
        return loss+penalty*np.square(w).sum()/2,(joined.T@jac+penalty*w).ravel()
    opt = minimize(objective,start.ravel(),jac=True,method='L-BFGS-B',
                   options={'maxiter':1400,'ftol':1.e-7})
    if not opt.success:
        raise RuntimeError(opt.message)
    bias,*weights = np.split(opt.x.reshape(width,ntypes),cuts)
    evidence = np.stack([x[query]@w for x,w in zip(xs,weights,strict=True)],axis=1)
    return bias.ravel(),evidence


def gates(bias, evidence, missing, adaptive):
    n, m, k = evidence.shape
    features = [np.ones((n,m))]
    if adaptive:
        own = softmax(evidence+bias,axis=2)
        other = softmax(evidence.sum(1)[:,None,:]-evidence+bias,axis=2)
        mix = (own+other)/2
        def entropy(p):
            return -(p*np.log(p.clip(1.e-12))).sum(2)
        ambiguity = entropy(own)/np.log(k)
        conflict = (entropy(mix)-(entropy(own)+entropy(other))/2)/np.log(2)
        p = own[:,:,TYPE==1].sum(2)
        q = other[:,:,TYPE==1].sum(2)
        features += [ambiguity,conflict,(2*p-1)*(2*q-1),missing]
    return np.stack(features,axis=2)


def attach(bias, evidence, missing, y, support_count, adaptive):
    x = gates(bias,evidence,missing,adaptive)
    m,d = x.shape[1:]
    xt = x[:support_count]
    source = evidence[:support_count]
    def objective(flat):
        v = flat[:-1].reshape(m,d)
        w = 2*expit((xt*v).sum(2))
        merged = bias+(w[:,:,None]*source).sum(1)+flat[-1]*TYPE
        loss,jac = probability_loss(merged,y)
        deriv = (jac[:,None,:]*source).sum(2)*w*(1-w/2)
        grad = np.r_[(deriv[:,:,None]*xt).sum(0).ravel(),(jac@TYPE).sum()]
        # Same smooth shrinkage in constant and passenger-dependent arms.
        return loss+5*np.dot(flat,flat),grad+10*flat
    opt = minimize(objective,np.zeros(m*d+1),jac=True,method='L-BFGS-B',
                   options={'maxiter':140,'ftol':1.e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    v = opt.x[:-1].reshape(m,d)
    xq = x[support_count:]
    weight = 2*expit((xq*v).sum(2))
    z = bias+(weight[:,:,None]*evidence[support_count:]).sum(1)+opt.x[-1]*TYPE
    score = logsumexp(z[:,TYPE==1],axis=1)-logsumexp(z[:,TYPE==0],axis=1)
    return score, weight


def fit(views,missing,y,groups,train,query):
    models = []
    weights = []
    for a,b in GroupKFold(2,shuffle=True,random_state=29155).split(train,groups=groups[train]):
        ctx,cal = train[a],train[b]
        assert not np.isin(groups[ctx],groups[cal]).any()
        assert not np.isin(groups[train],groups[query]).any()
        both = np.r_[cal,query]
        bias,evidence = classifier(views,y,ctx,both)
        z = bias+evidence[len(cal):].sum(1)
        raw = logsumexp(z[:,TYPE==1],axis=1)-logsumexp(z[:,TYPE==0],axis=1)
        constant,_ = attach(bias,evidence,missing[both],y[cal],len(cal),False)
        flexible,weight = attach(bias,evidence,missing[both],y[cal],len(cal),True)
        models.append(np.column_stack([raw,constant,flexible]))
        weights.append(weight)
    return np.stack(models,axis=1),np.stack(weights,axis=1)


def policies(scores, parent, confidence):
    plain,constant,adaptive = scores.mean(1).T
    veto = (scores[:,:,2]>=0)!=parent[:,None]
    opp = (adaptive>=0)!=parent
    sign = np.where(parent,-1.,1.)
    delta = (adaptive-constant)*sign
    return {'all_adaptive_dissent':opp,'constant_dissent':(constant>=0)!=parent,
            'adaptive_crossing':opp&((constant>=0)==parent),
            'both_direct':veto.all(1),'increment':opp&(delta>confidence),
            PRIMARY:veto.all(1)&(delta>confidence),
            'increment_vs_unweighted':veto.all(1)&((adaptive-plain)*sign>confidence)}


def evaluation(scores,parent,conf,scopes,y,fold,solo):
    n=len(y)
    wrong=parent[:n]!=y
    scope=dict(scopes,party=scopes['all']&~solo[:n],hard_party=scopes['hard']&~solo[:n],
               hard_solo=scopes['hard']&solo[:n])
    result={}
    for name,mask in policies(scores,parent,conf).items():
        row={}
        for label,m in scope.items():
            fixed=int((mask[:n]&m&wrong).sum())
            harmed=int((mask[:n]&m&~wrong).sum())
            row[label]={'fixed':fixed,'harmed':harmed,'net':fixed-harmed,'rows':int(m.sum()),
                        'parent_errors':int((m&wrong).sum())}
        delta=mask[:n]*np.where(wrong,1,-1)
        row['net_per_fold']=[int(delta[scopes['all']&(fold==k)].sum()) for k in range(8)]
        row['test_changes']=int(mask[n:].sum())
        result[name]=row
    return result


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    views=matrices(frame)
    missing=np.column_stack([frame[['HomePlanet','CryoSleep','Destination','VIP','Age']].isna().mean(axis=1),
                             frame[['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']].isna().mean(axis=1),
                             frame.Cabin.isna(),solo])
    report=dict(primary=PRIMARY,reference='Scored 82.464% coupled-service release, ref 59105828.',
                design='Four views contribute logits on six shared hidden passenger types; three per transport outcome. Learn type scores directly by conditional outcome log loss. On entirely disjoint calibration bookings, learn each source weight from its type entropy, divergence from the other views, class agreement and observed source omission. Constant source weights form the same-support control. Swap the two support halves and average.',
                coverage='All passengers, including solo orders. Missing neighboring information is explicit for solo bookings. No passenger name.',
                prior_work='Earlier latent-class and dependency-tree mixtures maximize a generative manifest likelihood; previous two-view reliability learned which hard outcome to trust. Here supervision targets conditional outcome log likelihood, the gates act on shared subtype evidence before outcome marginalization, and two independent contexts must disagree with the incumbent.',
                limitation='Subtype identities are unconstrained within the two transport outcomes and not interpreted causally. Repeated protocols share passenger labels and historical parent choices. Margin from the held-out foundation median is a proxy for incumbent confidence.',
                results={})
    OUT.mkdir(exist_ok=True)
    saved={}
    def predict(tag,f):
        scores=np.full((len(ids),2,3),np.nan)
        weights=np.full((len(ids),2,4),np.nan)
        for k in range(9):
            t=np.flatnonzero(f!=k)
            q=np.flatnonzero(f==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'full_fit.npz')
            if not path.exists():
                p,w=fit(views,missing,y,groups,t,q)
                np.savez_compressed(path,train=t,query=q,labels=y[t],ids=ids[q],scores=p,weights=w)
            with np.load(path) as z:
                for key,a in [('train',t),('query',q),('labels',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(z[key],a)
                scores[q],weights[q]=z['scores'],z['weights']
            print(tag,k,len(q),flush=True)
        assert np.isfinite(scores).all() and (weights>0).all() and (weights<2).all()
        return scores,weights
    for tag,fold in folds.items():
        s,w=predict(tag,fold)
        saved[tag]=s
        with np.load(ART/'nov29_frozen_representation_reach/aligned.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids[:n])
            masks[tag]['old_unreached_and_current']=z[tag+'_eligible']&(z[tag+'_incumbent']==base[tag][:n])
        report['results'][tag]=evaluation(s,base[tag],conf,masks[tag],y,fold,solo)
        report['results'][tag]['fitted_weights_10th_50th_90th']=np.quantile(w[:n],[.1,.5,.9],axis=(0,1)).tolist()
        logits = s[:n].mean(1)
        report['results'][tag]['standalone_accuracy'] = ((logits>=0)==y[:,None]).mean(0).tolist()
        report['results'][tag]['standalone_log_loss'] = (np.logaddexp(0,logits)-logits*y[:,None]).mean(0).tolist()
        hard = masks[tag]['hard']
        shifted = (logits[:,1]>=0)!=(logits[:,2]>=0)
        hard_wrong = base[tag][:n]!=y
        report['results'][tag]['source_weight_crossings_vs_constant'] = {
            'all_changed':int(shifted.sum()),'all_fixed':int((shifted&((logits[:,2]>=0)==y)).sum()),
            'hard_changed':int((shifted&hard).sum()),
            'hard_newly_reverses_parent_wrong':int((shifted&hard&hard_wrong&((logits[:,2]>=0)==y)).sum()),
            'hard_newly_reverses_parent_correct':int((shifted&hard&~hard_wrong&((logits[:,2]>=0)!=y)).sum())}
        print(tag,report['results'][tag][PRIMARY]['all'],report['results'][tag][PRIMARY]['hard'],flush=True)
    # Refit the prespecified primary only if it improves over the scored incumbent on both original splits.
    if all(v[PRIMARY]['all']['net']>0 for v in report['results'].values()):
        verification=np.empty(n,int)
        for k,(_,q) in enumerate(GroupKFold(8,shuffle=True,random_state=29266).split(y,groups=g)):
            verification[q]=k
        s,_=predict('replication',verification)
        saved['replication']=s
        report['replication']={tag:evaluation(s,b,conf,masks[tag],y,verification,solo)[PRIMARY] for tag,b in base.items()}
    np.testing.assert_array_equal(saved['random'][n:],saved['ordered'][n:])
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,random_fold=folds['random'],ordered_fold=folds['ordered'],
                        random_parent=base['random'],ordered_parent=base['ordered'],confidence=conf,**saved)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
