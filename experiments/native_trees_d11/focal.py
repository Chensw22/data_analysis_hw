"""A fixed native focal-loss fit and its binary population-optimum probability link."""
from pathlib import Path
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from catboost import CatBoostRegressor,Pool
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features,CATEGORIES
from experiments.catboost_single_missing_d03.run import SETTINGS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from online_iteration_d11 import freeze,replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_trees_d11/focal'
REPORT=ROOT/'reports/native_trees_d11'
PARAMS=SETTINGS|dict(thread_count=1,eval_metric='Logloss',leaf_estimation_method='Newton',
                     leaf_estimation_iterations=1,boost_from_average=False)


class FocalObjective:
    def calc_ders_range(self,approxes,targets,weights):
        result=[]
        for i in range(len(approxes)):
            a=approxes[i]
            if a>=0:p=1/(1+math.exp(-a))
            else:
                e=math.exp(a);p=e/(1+e)
            p=min(max(p,1e-12),1-1e-12);q=1-p
            if targets[i]>.5:
                gradient=q*q*(2*p*math.log(p)-q)
                curvature=q*q*(2*p*math.log(p)*(q-2*p)+5*p*q)
            else:
                gradient=p*p*(p-2*q*math.log(q))
                curvature=p*p*(2*q*math.log(q)*(p-2*q)+5*p*q)
            weight=1 if weights is None else weights[i]
            result.append((-gradient*weight,-max(curvature,1e-6)*weight))
        return result


def link(score):
    p=np.clip(expit(score),1e-12,1-1e-12);q=1-p
    positive=q*q*(2*p*np.log(p)-q)
    negative=p*p*(p-2*q*np.log(q))
    return negative/(negative-positive)


def check_derivatives():
    scores=np.array([-6.,-3.,-1.,0.,1.,3.,6.]);eps=1e-4
    report=[]
    for y in (0.,1.):
        p=expit(scores);q=1-p
        grad=q*q*(2*p*np.log(p)-q) if y else p*p*(p-2*q*np.log(q))
        hess=q*q*(2*p*np.log(p)*(q-2*p)+5*p*q) if y else p*p*(2*q*np.log(q)*(p-2*q)+5*p*q)
        def loss(a):
            pp=expit(a);pt=pp if y else 1-pp
            return -(1-pt)**2*np.log(pt)
        numerical_grad=(loss(scores+eps)-loss(scores-eps))/(2*eps)
        numerical_hess=(loss(scores+eps)-2*loss(scores)+loss(scores-eps))/eps**2
        np.testing.assert_allclose(grad,numerical_grad,atol=2e-8,rtol=1e-6)
        np.testing.assert_allclose(hess,numerical_hess,atol=4e-6,rtol=1e-3)
        reported=-np.array(FocalObjective().calc_ders_range(scores,np.full(7,y),None))
        np.testing.assert_allclose(reported[:,0],grad,atol=1e-14)
        np.testing.assert_allclose(reported[:,1],np.maximum(hess,1e-6),atol=1e-14)
        report.append(dict(target=y,gradient_max_error=float(abs(grad-numerical_grad).max()),
                           curvature_max_error=float(abs(hess-numerical_hess).max())))
    eta=link(scores);p=expit(scores);q=1-p
    positive=q*q*(2*p*np.log(p)-q);negative=p*p*(p-2*q*np.log(q))
    np.testing.assert_allclose(eta*positive+(1-eta)*negative,0,atol=1e-14)
    assert np.all(np.diff(eta)>0) and link(np.array([0.]))[0]==.5
    return report


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    checked=check_derivatives()
    frame,y,groups,ids=build_features();rid,ry,parent,known,late=load()
    np.testing.assert_array_equal(ids,rid);np.testing.assert_array_equal(y,ry)
    protocol=dict(method='CatBoost with native binary focal loss, gamma=2 and equal class weights.',
                  rationale='Reduce easy-observation gradients so difficult original and partner-feature interactions receive more training influence.',
                  prior_work='Mitra focal training was tested earlier; this is a new native CatBoost fit on production25 fields, not a reweighting of frozen output models.',
                  settings=PARAMS|dict(loss_function='custom focal gamma2'),curvature_floor=1e-6,
                  curvature='Analytic focal Hessian floored at 1e-6 for Newton leaf updates; negative curvature is deliberately replaced.',
                  probability_link='eta=g_negative/(g_negative-g_positive), solving zero population gradient under the focal loss; not the raw sigmoid score.',
                  derivative_check=checked,transfer_weight=.5,source_sha256=sha256(Path(__file__)))
    (REPORT/'focal_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    result={};full_packet=None
    for tag in ['full','fold4']:
        t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
        assert not np.intersect1d(groups[t],groups[q]).size
        train=Pool(frame.iloc[t],y[t].astype(float),cat_features=[v for v in frame if v in CATEGORIES],group_id=groups[t],thread_count=1)
        model=CatBoostRegressor(**(PARAMS|dict(loss_function=FocalObjective())));model.fit(train)
        score=model.predict(frame.iloc[q],prediction_type='RawFormulaVal',thread_count=1);new=link(score)
        path=OUT/f'{tag}.cbm';model.save_model(str(path))
        back=CatBoostRegressor();back.load_model(str(path))
        np.testing.assert_array_equal(score,back.predict(frame.iloc[q],prediction_type='RawFormulaVal',thread_count=1))
        source=ROOT/('artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz'
                     if tag=='full' else 'artifacts/booking_party_matching_d06/fold4.npz')
        with np.load(source) as z:
            np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new' if tag=='full' else 'real']
        packet=dict(ids=ids[q],parent=parent[q],old=old,new=new,weight=.5,recipe='increment')
        pred=replay(packet)
        np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,labels=y[t],raw_score=score,**packet)
        info=dict(rows=len(q),model_sha256=sha256(path),source_sha256=sha256(source),reload_difference=0,
                  probability_range=[float(new.min()),float(new.max())])
        if tag=='full':
            full_packet=packet;info['changes']=int(np.sum((pred>=.5)!=(parent[q]>=.5)))
        else:
            info['native']=comparison(y[q],old,new);info['transfer']=comparison(y[q],parent[q],pred)
        result[tag]=info;print(tag,info,flush=True)
    result['seconds']=time.monotonic()-start
    result['proposal']=freeze('focal_partner',full_packet,
                             dict(method=protocol['method'],study='reports/native_trees_d11/focal_results.json',
                                  protocol_sha256=sha256(REPORT/'focal_protocol.json'),full=result['full'],
                                  pilot=result['fold4'],exploratory=True))
    (REPORT/'focal_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):main()
