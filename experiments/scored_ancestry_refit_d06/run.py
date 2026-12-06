"""Refit the actual scored ancestry, retaining four-way probability averaging exactly."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import scored_context_incumbent as stages
from scored_causilo_incumbent import load as first
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.causilo_regional_background_d04.run import freeze
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.lightpfn_d02.run import load_manifest
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/scored_ancestry_refit_d06"
REPORT = ROOT / "reports" / OUT.name
REFS = ["59254610","59258194","59260190","59325896","59326492","59334900","59376537"]
LOADERS = (first, stages.load_cluster, stages.load_four_member, stages.load_eight_region,
           stages.load_crossed_region, stages.load_label_sensitive, stages.load_booking_conformity)
NNULL = 16


def log_odds(p):
    return logit(np.clip(p,1e-12,1-1e-12))


def data():
    ids,y,m,known,late = load_members()
    hist=[]
    for fn in LOADERS:
        order,labels,p,scope,last=fn()
        for a,b in ((ids,order),(y,labels),(known,scope),(late,last)):
            np.testing.assert_array_equal(a,b)
        hist.append(log_odds(p))
    x=np.column_stack([*np.diff(np.stack(hist),axis=0),*(log_odds(m[1:])-log_odds(m[0]))])
    np.testing.assert_allclose(hist[0]+x[:,:6].sum(1),log_odds(m[0]),atol=1e-11,rtol=0)
    for j in range(3):
        np.testing.assert_allclose(hist[-1]+x[:,6+j],log_odds(m[j+1]),atol=1e-12,rtol=0)
    raw,y0,_,order=load_manifest()
    np.testing.assert_array_equal(order,ids)
    np.testing.assert_array_equal(y0,y)
    paid=(raw[["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]].to_numpy()>0).any(1)
    states=2*paid+(raw.BookingSize.to_numpy()>1)
    return ids,y,m.T,x,known,late,states


def parts(z,x,beta):
    updated=z+(x[:,:6]@beta[:6])[:,None]
    updated[:,1:] += x[:,6:]*beta[6:]
    m=expit(updated)
    return m, m.mean(1)


def nuisance(z,y):
    design=np.c_[np.ones(len(y)), log_odds(expit(z).mean(1))]
    prior=np.array([0.,1.])
    penalty=np.array([4.,16.])
    def loss(beta):
        eta=design@beta
        d=beta-prior
        return np.logaddexp(0,eta).sum()-y@eta+.5*(penalty*d)@d, design.T@(expit(eta)-y)+penalty*d
    res=minimize(loss,prior.copy(),jac=True,method="L-BFGS-B",bounds=[(None,None),(.05,5)],options={"ftol":1e-13})
    assert res.success,res.message
    return res.x


def objective(beta,z,x,y,cal):
    members,p=parts(z,x,beta)
    eta=cal[0]+cal[1]*log_odds(p)
    dg=(expit(eta)-y)*cal[1]/(p*(1-p)).clip(1e-15)
    weights=members*(1-members)/4
    gradient=np.r_[x[:,:6].T@(weights.sum(1)*dg), ((x[:,6:]*weights[:,1:])*dg[:,None]).sum(0)]
    return np.logaddexp(0,eta).sum()-y@eta+8*beta@beta,gradient+16*beta


def fit(z,x,y,cal):
    res=minimize(objective,np.zeros(9),args=(z,x,y,cal),jac=True,method="L-BFGS-B",
                 bounds=[(-1,1)]*9,options={"ftol":1e-13,"gtol":1e-8,"maxiter":120})
    assert res.success,res.message
    return res.x


def verify():
    rng=np.random.default_rng(8041)
    z=rng.normal(0,1,(49,4))
    x=rng.normal(0,1,(49,9))
    beta=rng.normal(0,.1,9)
    y=rng.integers(0,2,49)
    cal=np.array([.3,1.05])
    g=objective(beta,z,x,y,cal)[1]
    eps=1e-5
    numeric=[(objective(beta+e*eps,z,x,y,cal)[0]-objective(beta-e*eps,z,x,y,cal)[0])/(2*eps) for e in np.eye(9)]
    np.testing.assert_allclose(g,numeric,atol=1e-8)


def main():
    verify()
    ids,y,m,x,known,late,state=data()
    g=ids.astype("U4")
    z=log_odds(m)
    center=m.mean(1)
    n=len(y)
    test=np.arange(n,len(ids))
    early=known & ~late
    total=np.full((NNULL+1,n),np.nan)
    assert np.array_equal(np.isfinite(z[:n]).all(1),known)
    folds={}
    primary=None
    for j in range(5):
        t,q=get_rows(f"fold{j}")
        if j<4:
            assert not np.isin(g[np.r_[t,q]],g[:n][late]).any()
        else:
            np.testing.assert_array_equal(q,np.flatnonzero(late))
        train=np.flatnonzero(early & ~np.isin(g[:n],g[q]))
        assert not np.isin(g[train],g[q]).any()
        cal=nuisance(z[train],y[train])
        b=np.digitize(center[train],np.quantile(center[train],np.arange(1,10)/10))
        cells=state[train]*10+b
        weights=[]
        for k in range(NNULL+1):
            order=np.arange(len(train))
            if k:
                rng=np.random.default_rng(65200+k)
                for v in np.unique(cells):
                    hit=np.flatnonzero(cells==v)
                    order[hit]=rng.permutation(hit)
            beta=fit(z[train],x[train[order]],y[train],cal)
            total[k,q]=parts(z[q],x[q],.5*beta)[1]
            weights.append(beta)
        folds[str(j)]={"calibration":cal.tolist(),"trained":len(train),"training_bookings":len(np.unique(g[train])),
                       "query":len(q),"fit":weights[0].tolist(),"null_weights":np.stack(weights[1:]).tolist()}
        if j==4:
            primary=weights[0]
        print(j,comparison(y[q],center[q],total[0,q])["net"],flush=True)
    assert np.array_equal(np.isfinite(total).all(0),known)
    report={"protocol":sha256(REPORT/"protocol.json"),"lineage":REFS,"terminals":MEMBERS,"folds":folds}
    for name,mask in (("overall",known),("early",early),("later",late)):
        metrics=[comparison(y[mask],center[:n][mask],p[mask]) for p in total]
        report[name]={"real":metrics[0],"null_net":[v["net"] for v in metrics[1:]],
                      "median_null_net":float(np.median([v["net"] for v in metrics[1:]]))}
    raw=parts(z[test],x[test],.5*primary)[1]
    # Export using the project's canonical residual-packet format and round trip.
    pred=replay(center[test],center[test],raw,1.,1e-7)
    np.testing.assert_array_equal(pred>=.5,raw>=.5)
    report["changed_test"]=int(np.sum((pred>=.5)!=(center[test]>=.5)))
    eligible=report["overall"]["real"]["net"]>max(0,report["overall"]["median_null_net"]) and report["later"]["real"]["net"]>=0 and report["changed_test"]>0
    report["candidate"]=eligible
    temp=OUT/"replay.tmp.npz"
    np.savez_compressed(temp,ids=ids,labels=y,known=known,late=late,center=center,
                        members=m,features=x,weights=primary,held=total,raw_test=raw,protocol=report["protocol"])
    pack=OUT/"replay.npz"
    temp.replace(pack)
    report["replay_sha256"]=sha256(pack)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("overall/early/late",[(report[k]["real"]["net"],report[k]["median_null_net"]) for k in ("overall","early","later")],
          "changed",report["changed_test"],"candidate",eligible,flush=True)
    if eligible:
        freeze(ids[test],center[test],center[test],raw,pred,report,version="rank_first_scored_ancestry_refit",weight=1.)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
