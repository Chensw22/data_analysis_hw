"""Compare calibrated and prior-free predictions from complementary Causilo fits."""
import numpy as np
from scipy.special import expit
from pathlib import Path
from scored_neighborhood_incumbent import load,proxy,adjustments,odds
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.lightpfn_d02.run import load_manifest
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
A=ROOT/'artifacts'

def compose():
    ids,y,b,k,_=load()
    order,_,legacy,known,_=proxy()
    np.testing.assert_array_equal(order,ids)
    old=expit(odds(legacy)+adjustments(ids,legacy))
    old[np.isfinite(b)]=b[np.isfinite(b)]
    n=len(y)
    s=np.load(A/'final_ten_d10/source.npz')
    np.testing.assert_array_equal(s['ids'],ids)
    native=odds(s['native'])
    base=native[:,0]
    vals=np.full((len(ids),3),np.nan)
    region=native[:,2].copy()
    for j in [0,1,2,3,4,'full']:
        tag='full' if j=='full' else 'fold'+str(j)
        t,q=get_rows(tag)
        for i,name in enumerate(('causilo_native_eight_d03','causilo_paired_target_views_d03')):
            with np.load(A/f'{name}/{j}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                np.testing.assert_array_equal(z['train'],t)
                vals[q,i]=odds(z['p'].astype(float))
        src='fullfit' if j=='full' else tag
        with np.load(A/f'causilo_seed17771_d02/{src}.npz') as z:
            np.testing.assert_array_equal(z['train'],t)
            index={v:i for i,v in enumerate(z['ids'])}
            vals[q,2]=odds(z['probability'][[index[i] for i in ids[q]]].astype(float))
        if tag in ('full','fold4'):
            with np.load(A/f'native_symmetry_d12/category_order/{tag}_reversed_export.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                region[q]=odds(z['new'].astype(float))
    with np.load(A/'dec02_audit_exact_profile_donors/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        vote=(2*z['parent'].astype(float)-1)*np.log(2.)
    global_pool=np.column_stack([base,vals])
    local_pool=np.column_stack([region,native[:,5],native[:,6]])
    pooled=np.column_stack([global_pool,local_pool])
    median=np.median(pooled,axis=1)
    margin=odds(old)
    no_vote=margin-vote
    l=np.median(local_pool,axis=1)
    a=np.median(global_pool,axis=1)
    std=pooled.std(1)
    strong=(a*l>0)&(np.minimum(abs(a),abs(l))>std)
    shifts={
        'prior_free':-vote,
        'native_median':median-margin,
        'regional_global':(a+l)*.5-margin,
        'adaptive_prior':-vote*np.where(strong,1.,0.),
        'stability':np.where((a*l>0)&(base*a<0),a-base,0),
        'global_center':a-base,
        'global_trimmed':(np.sort(global_pool,axis=1)[:,1:3].mean(1)-base)*.5,
        'local_center':(l-region)*.5,
        'joint_center':(a-base)+(l-region)*.5,
        'coherent_shift':np.where((a-base)*(l-region)>0,np.sign(a-base)*np.minimum(abs(a-base),abs(l-region)),0),
        'global_consensus':np.where(np.min(vals,axis=1)>base,np.min(vals,axis=1)-base,
                            np.where(np.max(vals,axis=1)<base,np.max(vals,axis=1)-base,0)),
        'prior_scaled':np.clip(median,-1,1)*np.abs(vote)-vote,
        'debiased':.5*(median+no_vote)-margin,
    }
    extra=A/'challenge_d13/context_full.npz'
    if extra.exists():
        both=np.full(len(ids),np.nan)
        for tag in ('fold4','full'):
            file=A/f'challenge_d13/context_{tag}.npz'
            if not file.exists(): continue
            with np.load(file) as z:
                t,q=get_rows(tag)
                np.testing.assert_array_equal(z['ids'],ids[q])
                np.testing.assert_array_equal(z['t'],t)
                both[q]=odds(z['p'])
        confidence=np.where(np.sign(both)==np.sign(l),np.minimum(abs(l),abs(both)),0.)
        fresh=np.median(np.c_[both,a,l],axis=1)
        shifts.update(context_native=both-margin,context_mix=.5*(both-margin),
               context_evidence=.5*(both-base)+.5*(fresh-region),
               context_no_anchor=.5*(both-base)-vote,
               context_discount=.5*(both-base)-.5*vote,
               context_selective=.5*(both-base)-vote*np.clip(confidence/.6,0.,1.),
               context_blend=(2*both+a+l)/4-margin,
               context_agreement=np.where((both-base)*(l-region)>0,np.sign(both-base)*np.minimum(abs(both-base),abs(l-region)),0.),
               context_confirm=np.where((both-base)*(a-base)>0,np.sign(both-base)*np.minimum(abs(both-base),abs(a-base)),0.),
               context_conflict=np.where((both-margin)*(median-margin)>0,np.sign(both-margin)*np.minimum(abs(both-margin),abs(median-margin)),0.)*.5,
               context_global=both-base,context_pair=.5*(both-base),
               context_local=(both-region)*.5,
               context_robust=(np.median(np.c_[median,base,both],axis=1)-base),
               context_pooled=np.mean(np.c_[both,a,l],axis=1)-margin,
               context_vote=.5*(both+no_vote)-margin)
        # Only override on agreement of the new risk model, a seven-model
        # median and a pool giving equal voice to global and regional fits.
        agreement=(both*median>0)&(median*(a+l)>0)
        shifts['context_unanimous']=np.where(agreement,median-margin,0.)
        shifts['context_unanimous_half']=.5*shifts['context_unanimous']
        for key,value in shifts.items():
            if key.startswith('context_'):
                value[~np.isfinite(both)]=np.nan
    return ids,y,old,known,k,shifts

def compare(s,name):
    ids,y,b,known,k,shifts=s
    n=len(y)
    d=shifts[name]
    out=expit(odds(b)+d)
    record=dict(changed=int(((out[n:]>=.5)!=(b[n:]>=.5)).sum()))
    for tag,m in (('proxy_with_current_fold4',known),('matched',k)):
        if not np.isfinite(d[:n][m]).all():continue
        prev=(b[:n][m]>=.5)==y[m]
        now=(out[:n][m]>=.5)==y[m]
        record[tag]=[int((~prev&now).sum()),int((prev&~now).sum()),int(now.sum())]
    return record

if __name__=='__main__':
    with threadpool_limits(1):
        s=compose()
        for name in s[-1]:
            print(name,compare(s,name))
