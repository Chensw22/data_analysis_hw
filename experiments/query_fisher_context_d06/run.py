"""Query-weighted Fisher design using strictly matched, single-passenger exchanges."""
import os
for variable in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.gradient_context_d06 import run as old
from experiments.xtab_d06.evaluate import metrics,paired
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/query_fisher_context_d06"
REPORT=ROOT/"reports/query_fisher_context_d06"
ARMS=("geometry","uniform","real","shuffled","full")


def setup(fields,p,labels,seed):
    # Preserve the previous full RNG stream for the exact paired assignment; only the readout basis is smaller.
    rng=np.random.default_rng(seed)
    a,b=rng.choice(np.arange(4096),(2,1024))
    bandwidth=np.median(np.linalg.norm(fields[a]-fields[b],axis=1))
    freq=rng.normal(size=(fields.shape[1],64))
    phase=fields@freq[:,:15]/bandwidth
    phi=np.column_stack((np.ones(len(phase)),np.cos(phase),np.sin(phase)))
    octile=np.searchsorted(np.quantile(p[:4096],np.arange(1,8)/8),p[:4096])
    linear=fields[:4096]@rng.normal(size=fields.shape[1])
    pairs=np.lexsort((linear,octile,labels)).reshape(-1,2)
    return phi,pairs[rng.permutation(len(pairs))],8*labels+octile


def precision(factors,selection):
    matrix=factors[selection]
    return matrix.T@matrix+(.004*len(selection))*np.eye(matrix.shape[1])


def swap_terms(inverse,objective,outgoing,incoming):
    deleted=inverse@outgoing
    rem=1-outgoing@deleted
    assert rem>0
    inserted=inverse@incoming+deleted*((deleted@incoming)/rem)
    add=1+incoming@inserted
    gain=deleted@objective@deleted/rem-inserted@objective@inserted/add
    return gain,deleted,inserted,rem,add


def select(factors,objective,pairs,start,strata):
    chosen=start.copy()
    invert=lambda ix:np.linalg.inv(precision(factors,ix))
    before_inverse=invert(start)
    before=float(np.trace(objective@before_inverse))
    verified=False
    exchanges=[]
    for order in (range(len(chosen)),range(len(chosen)-1,-1,-1)):
        inv=invert(chosen)
        accepted=0
        for i in order:
            a,b=pairs[i]
            if strata[a]!=strata[b]:continue
            out=chosen[i]
            enter=b if out==a else a
            diff,z,u,d1,d2=swap_terms(inv,objective,factors[out],factors[enter])
            if not verified:
                changed=chosen.copy();changed[i]=enter
                exact=invert(changed)
                updated=inv+np.outer(z,z)/d1-np.outer(u,u)/d2
                np.testing.assert_allclose(updated,exact,rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(diff,np.trace(objective@(exact-inv)),rtol=1e-7,atol=1e-13)
                verified=True
            if diff < -1e-15:
                inv+=np.outer(z,z)/d1-np.outer(u,u)/d2
                chosen[i]=enter;accepted+=1
        np.testing.assert_allclose(inv,invert(chosen),rtol=2e-9,atol=1e-11)
        exchanges.append(accepted)
    after=float(np.trace(objective@invert(chosen)))
    assert verified and after<=before+1e-12 and np.all(np.any(chosen[:,None]==pairs,axis=1))
    np.testing.assert_array_equal(np.bincount(strata[chosen],minlength=16),np.bincount(strata[start],minlength=16))
    return chosen,dict(before=before,after=after,accepted_by_pass=exchanges)


def check_curvature(phi,p,y,chosen,eta):
    # The independent finite difference takes derivatives of the negative log likelihood, not the trace code.
    vec=np.sin(np.arange(1,phi.shape[1]+1));vec/=np.linalg.norm(vec)
    direction=phi[chosen]@vec
    def evaluate(step):
        v=eta[chosen]+step*direction
        return np.sum(np.logaddexp(0,v)-y[chosen]*v)+.5*.004*len(chosen)*step**2
    h=.001
    diff=(evaluate(h)+evaluate(-h)-2*evaluate(0))/(h*h)
    analytic=np.sum((p[chosen]*(1-p[chosen]))*direction**2)+.004*len(chosen)
    np.testing.assert_allclose(diff,analytic,rtol=2e-6,atol=2e-5)
    return float(abs(diff-analytic))


def region(fields,p,y,baseline,seed):
    phi,pairs,strata=setup(fields,p,y,seed)
    count=len(y)
    assert count==4096 and len(baseline)==2048
    assert np.all(np.any(baseline[:,None]==pairs,axis=1)) and len(np.unique(baseline))==2048
    eta=old.odds(p)
    np.testing.assert_allclose(expit(eta),p,rtol=0,atol=1e-7)
    factors=phi[:count]*np.sqrt(p[:count]*(1-p[:count]))[:,None]
    query=phi[count:]
    selected={'geometry':baseline}
    weights=(p[count:]*(1-p[count:]))**2
    details=dict(query=len(query),frozen_cross_stratum_pairs=int(np.sum(strata[pairs[:,0]]!=strata[pairs[:,1]])),
                 curvature_abs_error=check_curvature(phi,p,y,baseline,eta),optimization={},variance={})
    if not len(query):
        selected.update({name:baseline.copy() for name in ('uniform','real','shuffled')})
        return np.empty((5,0)),selected,details
    shuffled=np.random.default_rng(9001+seed).permutation(weights)
    measure={'uniform':np.ones(len(query)),'real':weights,'shuffled':shuffled}
    objective={k:(query.T*v)@query/len(query) for k,v in measure.items()}
    for name,A in objective.items():
        selected[name],details['optimization'][name]=select(factors,A,pairs,baseline,strata)
    selected['full']=np.arange(count)
    ask=np.arange(count,len(phi))
    pred=[]
    for name in ARMS:
        ix=selected[name];H=precision(factors,ix)
        # Independent per-query leverage from linear solves, rather than a trace of the update inverse.
        leverage=np.einsum('ij,ji->i',query,np.linalg.solve(H,query.T))
        assert (leverage>0).all()
        check=np.linalg.inv(H)
        details['variance'][name]={k:float(np.mean(v*leverage)) for k,v in measure.items()}
        for k,v in details['variance'][name].items():
            np.testing.assert_allclose(v,np.trace(objective[k]@check),rtol=2e-10,atol=1e-13)
        pred.append(old.readout(phi,eta,y,ix,ask))
    return np.stack(pred),selected,details


def run_fold(tag,x,y,ids):
    t,q=old.get_rows(tag)
    assert not np.intersect1d(ids[t].astype('U4'),ids[q].astype('U4')).size
    p,teacher_sources=old.teacher(tag,ids,t,q)
    fields=old.manifest_coordinates(x,t)
    dist,route=old.distances(x,t,q)
    pools=np.sort(np.argsort(dist,axis=0,kind='stable')[:4096].T,axis=1)
    cache=old.OUT/f'{tag}.npz'
    with np.load(cache) as z:
        for key,value in (('t',t),('q',q),('ids',ids[q]),('labels',y[t]),('route',route),('teacher',teacher_sources),
                          ('protocol',sha256(old.REPORT/'protocol.json'))):np.testing.assert_array_equal(z[key],value)
        baseline=z['support'][:,0,:]
    if tag.startswith('fold'):
        with np.load(ROOT/f'artifacts/causilo_joint_4096_d05/{tag}.npz') as z:
            np.testing.assert_array_equal(np.sort(t[pools],axis=1),z['pools'])
    pred=np.full((len(ARMS),len(q)),np.nan);supports=[]; details=[]
    for i,pool in enumerate(pools):
        ask=np.flatnonzero(route==i)
        absolute=t[pool]
        lookup={idx:j for j,idx in enumerate(absolute)}
        orig=np.array([lookup[row] for row in baseline[i]])
        raw=fields[np.r_[absolute,q[ask]]]
        prob=p[np.r_[pool,len(t)+ask]]
        value,selection,stats=region(raw,prob,y[absolute],orig,5801+i)
        pred[:,ask]=value;details.append(stats)
        supports.append(np.stack([absolute[selection[n]] for n in ARMS[:-1]]))
    assert np.isfinite(pred).all()
    return t,q,pred,np.stack(supports),route,details,dict(earlier_support_sha256=sha256(cache),teacher=teacher_sources.tolist())


def evaluate(y,parent,pred,mask,mask_late,outer,details):
    names=['all','later',*(f'fold{i}' for i in range(5))]
    scopes=[mask,mask_late,*(outer==i for i in range(5))]
    out={}
    for n,m in zip(names,scopes,strict=True):
        native=pred[:,m];ref=parent[m];target=y[m]
        scored={}
        for k,v in zip(ARMS,native,strict=True):
            blend=old.replay(ref,native[0],v,.25,1e-7)
            def stats(v,base):
                return {**metrics(target,v),**paired(target,v,base)}
            scored[k]=dict(native=stats(v,native[0]),transfer=stats(blend,ref),gap_to_full=float(np.abs(v-native[-1]).mean()))
        out[n]=scored
    rows=[r for regions in details.values() for r in regions if r['query']]
    denom=sum(r['query'] for r in rows)
    var={arm:{name:sum(r['query']*r['variance'][arm][name] for r in rows)/denom for name in ('uniform','real','shuffled')} for arm in ARMS}
    native=out['all']['real']['native']
    transfer={k:out['all'][k]['transfer']['net'] for k in ARMS}
    qualify=(var['real']['real']<min(var['uniform']['real'],var['shuffled']['real']) and
             (native['net']>0 or native['log_loss']<out['all']['geometry']['native']['log_loss']) and
             transfer['real']>max(0,transfer['uniform'],transfer['shuffled']))
    return dict(scopes=out,average_variance=var,qualifies=bool(qualify),observations=denom)


def main():
    x,y,_,ids=old.load_manifest()
    roster,truth,members,known,later=old.load_members()
    np.testing.assert_array_equal(roster,ids);np.testing.assert_array_equal(truth,y)
    center=members.mean(0); protocols=sha256(REPORT/'protocol.json')
    results={}; bags={}; audits={}; hashes={};start=perf_counter()
    for partition in ('fold','alt'):
        oof=np.full((len(ARMS),len(y)),np.nan);outer=np.full(len(y),-1)
        parent=np.full(len(y),np.nan);detail={}
        for i in range(5):
            tag=partition+str(i);tick=perf_counter()
            t,q,pr,s,route,d,key=run_fold(tag,x,y,ids)
            assert np.all(outer[q]==-1)
            outer[q]=i;oof[:,q]=pr
            parent[q]=old.references(tag,ids,y,center)['four_model'] if partition=='alt' else center[q]
            bags[tag]=dict(t=t,q=q,ids=ids[q],route=route,support=s)
            audits[tag]=d;hashes[tag]=key;detail[tag]=d
            print(tag,len(q),round(perf_counter()-tick,2),flush=True)
        valid=known if partition=='fold' else np.ones(len(y),bool)
        np.testing.assert_array_equal(outer>=0,valid)
        result=evaluate(y,parent,oof,valid,later,outer,detail)
        results[partition]=result
        np.savez_compressed(OUT/f'{partition}_held.npz',ids=ids[:len(y)],y=y,outer=outer,parent=parent,p=oof,arms=ARMS,protocol=protocols)
    eligible=all(z['qualifies'] for z in results.values()) and results['fold']['scopes']['later']['real']['transfer']['net']>=0
    if eligible:
        for tag,entries in bags.items():
            np.savez_compressed(OUT/f'{tag}_support.npz',**entries,arms=ARMS[:-1],protocol=protocols)
    output=dict(protocol_sha256=protocols,source_hashes=hashes,partitions=results,regions=audits,
                qualifies_for_native=eligible,elapsed_seconds=perf_counter()-start)
    (REPORT/'results.json').write_text(json.dumps(output,indent=2)+'\n')
    for n,r in results.items():
        print(n,{k:(z['native']['net'],z['transfer']['net'],round(r['average_variance'][k]['real'],9)) for k,z in r['scopes']['all'].items()})
    print('eligible',eligible)


if __name__=='__main__':
    with threadpool_limits(1):main()
