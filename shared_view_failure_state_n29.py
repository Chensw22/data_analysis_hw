"""Compare independent input-view failures to a supervised latent state that raises all failure odds."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from age_hazard_evidence_n29 import tree
from cabin_basket_champion_n29 import ART, ROOT, data
from paired_view_interactions_n28 import matrices

OUT=ART/'nov29_shared_view_failure_state'
REPORT=ROOT/'reports/nov23_matched_learning_curve/shared_view_failure_state.json'
PRIMARY='joint_state_increment'


def design(frame,solo):
    reg,fees,berth,party=matrices(frame)
    ctx=np.c_[frame.CryoSleep.eq(True),frame.CryoSleep.isna(),frame.HomePlanet.eq('Europa'),
              frame.HomePlanet.eq('Earth'),frame.Age.lt(13),frame.Age.isna(),frame.Cabin.isna(),
              frame.Destination.eq('55 Cancri e'),solo]
    # Three strictly distinct data sources and a fourth classifier with joint access.
    return [reg,fees,berth,np.c_[reg,fees,berth,party]],ctx


def held_views(views,y,groups,t,q):
    inner=np.full((len(t),len(views)),np.nan)
    query=[]
    for a,b in GroupKFold(3,shuffle=True,random_state=29039).split(t,groups=groups[t]):
        tr,h=t[a],t[b]
        assert not np.isin(groups[tr],np.r_[groups[h],groups[q]]).any()
        cols=[]
        for j,x in enumerate(views):
            model=tree().set_params(n_estimators=105,num_leaves=11,min_child_samples=35)
            model.fit(x[tr],y[tr])
            score=model.predict_proba(x[np.r_[h,q]])[:,1]
            inner[b,j]=score[:len(h)]
            cols.append(score[len(h):])
        query.append(np.column_stack(cols))
    assert np.isfinite(inner).all()
    return inner,np.stack(query,axis=1)


def feature_pack(context,p):
    # The context has no vote direction. Only its magnitude is used when modelling error rates.
    strength=np.abs(logit(p.clip(.006,.994)))
    return np.c_[np.ones(len(p)),context,strength,strength.mean(1)*context[:,0],
                 strength.max(1),strength.std(1)]


def likelihood_model(x,errors,shared):
    dims,views=x.shape[1],errors.shape[1]
    width=dims*views
    start=np.zeros(width+(dims+views if shared else 0))
    if shared:
        start[width]=-1.4
        start[-views:]=1.8
    def objective(vec):
        w=vec[:width].reshape(dims,views)
        z=x@w
        ll0=(errors*z-np.logaddexp(0,z)).sum(1)
        if shared:
            gamma=vec[width:width+dims]
            raw=vec[-views:]
            effect=np.logaddexp(0,raw)
            high=z+effect
            h=x@gamma
            l0=ll0-np.logaddexp(0,h)
            l1=(errors*high-np.logaddexp(0,high)).sum(1)-np.logaddexp(0,-h)
            joint=np.logaddexp(l0,l1)
            resp=np.exp(l1-joint)
            eh=resp[:,None]*(expit(high)-errors)
            error=eh+(1-resp[:,None])*(expit(z)-errors)
            grad=np.r_[(x.T@error).ravel(),x.T@(expit(h)-resp),(eh.sum(0)*expit(raw))]
        else:
            joint=ll0
            grad=(x.T@(expit(z)-errors)).ravel()
        residual=vec-start
        return -joint.sum()+4*np.dot(residual,residual),grad+8*residual
    opt=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':450,'ftol':2.e-8})
    if not opt.success:raise RuntimeError(opt.message)
    def predict(xx,e):
        w=opt.x[:width].reshape(dims,views)
        z=xx@w
        ll0=(e*z-np.logaddexp(0,z)).sum(1)
        if not shared:return ll0
        h=xx@opt.x[width:width+dims]
        high=z+np.logaddexp(0,opt.x[-views:])
        ll1=(e*high-np.logaddexp(0,high)).sum(1)
        return np.logaddexp(ll0-np.logaddexp(0,h),ll1-np.logaddexp(0,-h))
    return predict


def align_null(e,x,ctx,rng):
    # Respect each outcome, each view's confidence quartile, source-record missingness
    # and the sleep/non-sleep distinction; remove rowwise alignment of the mistakes.
    ans=e.copy()
    for j in range(e.shape[1]):
        edges=np.unique(np.quantile(x[:,j],[.25,.5,.75]))
        cell=np.digitize(x[:,j],edges)+4*ctx[:,0].astype(int)+8*ctx[:,6].astype(int)
        for c in np.unique(cell):
            ix=np.flatnonzero(cell==c)
            ans[ix,j]=e[rng.permutation(ix),j]
    np.testing.assert_array_equal(ans.sum(0),e.sum(0))
    return ans


def predictions(context,query_context,inner,queries,y):
    x=feature_pack(context,inner)
    prior=LogisticRegression(C=.4,solver='newton-cholesky').fit(x,y)
    soft=np.c_[x,logit(inner.clip(.006,.994))]
    stack=LogisticRegression(C=.4,solver='newton-cholesky').fit(soft,y)
    models=[]
    for c in (False,True):
        keep=y==c
        errors=((inner[keep]>=.5)!=c).astype(float)
        null=align_null(errors,abs(inner[keep]-.5),context[keep],np.random.default_rng(29207+c))
        models.append([likelihood_model(x[keep],errors,False),likelihood_model(x[keep],errors,True),
                       likelihood_model(x[keep],null,True)])
    all_q=[]
    for p in queries.transpose(1,0,2):
        q=feature_pack(query_context,p)
        base=prior.decision_function(q)
        scores=[]
        for j in range(3):
            probs=[models[c][j](q,((p>=.5)!=c).astype(float)) for c in (0,1)]
            scores.append(base+probs[1]-probs[0])
        reference=stack.decision_function(np.c_[q,logit(p.clip(.006,.994))])
        all_q.append(np.column_stack([*scores,reference]))
    return np.stack(all_q,axis=1)


def rules(scores,ref,confidence):
    independent,joint,sham,stack=scores.mean(1).T
    flip=(joint>=0)!=ref
    orient=np.where(ref,-1.,1.)
    return {'direct_joint':flip,'direct_independent':(independent>=0)!=ref,
            'ordinary_soft_stack':(stack>=0)!=ref,'joint_crossing':flip&((independent>=0)==ref),
            PRIMARY:flip&((joint-independent)*orient>confidence),
            'replicated_increment':((scores[:,:,1]>=0)!=ref[:,None]).all(1)&((joint-independent)*orient>confidence),
            'real_over_shuffled':flip&((sham>=0)==ref),'shuffled_increment':((sham>=0)!=ref)&((sham-independent)*orient>confidence),
            'joint_over_soft_stack':flip&((stack>=0)==ref)}


def run():
    frame,y,g,ids,folds,conf,parents,masks,solo=data()
    n=len(y);groups=frame.PassengerId.str[:4].to_numpy()
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        previous=z['shared_solo']
    views,context=design(frame,solo)
    OUT.mkdir(exist_ok=True)
    report=dict(parent='ref 59109605, official 82.534%',primary=PRIMARY,
        method='Train four classifiers with registration, charges, cabin, or all inputs. A separate supervised mixture models whether those source votes will jointly fail. For each possible true outcome, a latent Bernoulli state raises all view error log odds by separate nonnegative shifts; its probability depends on observable context and individual confidences. Compute each possible outcome posterior from the observed votes using both conditional likelihoods and an estimated outcome prior.',
        controls='Identical conditional margins without a shared state, a joint state trained after shuffling error alignment within outcome and per-source confidence/record bins, and direct logistic soft stacking. Every base prediction used for learning these distributions excludes its own inner booking and the entire outer fold. All queries use three distinct inner fits.',
        limits='Latent state is a predictive model, with no measured causal interpretation. The all-fields view overlaps the three narrow views. Repeated validations reuse historical labels and parent selection.',protocols={})
    stored={}
    for tag,f in folds.items():
        scores=np.empty((len(ids),3,4));vpred=np.empty((len(ids),3,4))
        for k in range(9):
            t=np.flatnonzero(f!=k);q=np.flatnonzero(f==k) if k<8 else np.arange(n,len(ids))
            file=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not file.exists():
                inner,queries=held_views(views,y,groups,t,q)
                s=predictions(context[t],context[q],inner,queries,y[t])
                np.savez_compressed(file,t=t,q=q,labels=y[t],ids=ids[q],views=queries,scores=s)
            with np.load(file) as z:
                for key,val in [('t',t),('q',q),('labels',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(z[key],val)
                scores[q],vpred[q]=z['scores'],z['views']
            print(tag,k,flush=True)
        assert np.isfinite(scores).all()
        b=parents[tag];wrong=b[:n]!=y
        eligible=previous & masks[tag]['hard']
        pop=dict(masks[tag],historical_3007=previous,retained_recurring_solo=eligible)
        rows={}
        for name,act in rules(scores,b,conf).items():
            row={}
            for scope,mask in pop.items():
                fix=int((act[:n]&mask&wrong).sum());harm=int((act[:n]&mask&~wrong).sum())
                row[scope]=dict(fixed=fix,harmed=harm,net=fix-harm)
            a=act[:n]*np.where(wrong,1,-1)
            row['fold_net']=[int(a[pop['all']&(f==k)].sum()) for k in range(8)]
            row['test_changes']=int(act[n:].sum())
            rows[name]=row
        def scopes(mask):return dict(rows=int(mask.sum()),errors=int((mask&wrong).sum()))
        zz=scores[:n].mean(1)
        report['protocols'][tag]=dict(populations={name:scopes(m) for name,m in pop.items()},rules=rows,
            model_accuracy=((zz>=0)==y[:,None]).mean(0).tolist(),
            model_log_loss=(np.logaddexp(0,zz)-y[:,None]*zz).mean(0).tolist())
        stored[tag]=scores;stored[tag+'_views']=vpred
        print(tag,scopes(eligible),rows[PRIMARY]['all'],rows[PRIMARY]['retained_recurring_solo'],flush=True)
    np.testing.assert_array_equal(stored['random'][n:],stored['ordered'][n:])
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,historical_3007=previous,random_fold=folds['random'],
                ordered_fold=folds['ordered'],random_parent=parents['random'],ordered_parent=parents['ordered'],**stored)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
