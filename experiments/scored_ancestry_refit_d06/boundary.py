"""Weight bounded main-line corrections by exact, reachable binary decisions."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, softmax
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from experiments.scored_ancestry_refit_d06.run import data, log_odds, REFS, MEMBERS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/ancestry_boundary_vote_d06"
REPORT = ROOT / "reports" / OUT.name

def threshold(z):
    lo, hi = -z.max(1), -z.min(1)
    for _ in range(45):
        mid = (lo+hi)/2
        positive = expit(z+mid[:,None]).mean(1) >= .5
        lo = np.where(positive,lo,mid)
        hi = np.where(positive,mid,hi)
    h = (lo+hi)/2
    np.testing.assert_allclose(expit(z+h[:,None]).mean(1),.5,atol=1e-12,rtol=0)
    return h


def weights(t, parent, reach, delta, y, states, prior):
    truth = y[t]
    confidence = np.abs(parent[t]-.5)
    tier = np.digitize(confidence,np.quantile(confidence,np.arange(1,8)/8))
    cells = tier + 8*((parent[t]>=.5).astype(int) + 2*states[t])
    hit = reach[t]
    d = delta[np.searchsorted(np.flatnonzero(reach), t[hit])].astype(float)
    out = []
    for k in range(17):
        labels = truth.copy()
        if k:
            rng = np.random.default_rng(77200+k)
            for c in np.unique(cells):
                ix=np.flatnonzero(cells==c)
                labels[ix]=rng.permutation(truth[ix])
        counts = (2*labels[hit]-1)@d
        out.append(softmax(prior + np.log(1.5)*counts))
    return np.stack(out)


def vote(q, reach, x, z, parent, candidates, posterior):
    p=np.broadcast_to(parent[q],(len(posterior),len(q))).copy()
    active = np.flatnonzero(reach[q])
    for j in active:
        i=q[j]
        displacement=candidates@x[i,:6]
        order=np.argsort(displacement,kind="stable")
        cdf=posterior[:,order].cumsum(1)
        med=displacement[order[(cdf>=.5).argmax(1)]]
        p[:,j]=expit(z[i]+med[:,None]).mean(1)
        marks=(expit(z[i]+displacement[:,None]).mean(1)>=.5)
        vote_mass=posterior@marks.astype(float)
        confident=np.abs(vote_mass-.5)>1e-11
        np.testing.assert_array_equal(p[confident,j]>=.5,vote_mass[confident]>.5)
    return p


def main():
    ids,y,m,x,known,late,states=data()
    g=ids.astype("U4")
    n=len(y)
    roster=np.r_[np.flatnonzero(known),np.arange(n,len(ids))]
    z=log_odds(m)
    parent=m.mean(1)
    h=np.full(len(ids),np.nan)
    h[roster]=threshold(z[roster])
    radius=.5*np.abs(x[:,:6]).sum(1)
    reach=np.abs(h)<=radius
    np.testing.assert_array_equal(parent[roster]>=.5,h[roster]<=0)
    u=qmc.Sobol(6,scramble=True,seed=67432).random_base2(12)-.5
    candidates=np.vstack([np.zeros(6),u,-u])
    assert np.max(abs(candidates))<=.5
    prior=np.log(np.r_[.1,np.full(len(candidates)-1,.9/(len(candidates)-1))])
    d=x[reach,:6]@candidates.T
    delta=(d>=h[reach,None]).astype(np.int8)-(parent[reach,None]>=.5).astype(np.int8)
    assert (delta[:,0]==0).all()
    total=np.full((17,n),np.nan)
    test=np.arange(n,len(ids))
    r={"protocol":sha256(REPORT/"protocol.json"),"main_line":REFS,"end_branches":MEMBERS,"folds":{}}
    for k in range(5):
        allowed,q=get_rows(f"fold{k}")
        if k<4:
            assert not np.isin(g[np.r_[allowed,q]],g[:n][late]).any()
        else:
            np.testing.assert_array_equal(q,np.flatnonzero(late))
        t=np.flatnonzero(known & ~late & ~np.isin(g[:n],g[q]))
        post=weights(t,parent,reach,delta,y,states,prior)
        total[:,q]=vote(q,reach,x,z,parent,candidates,post)
        r["folds"][str(k)]={"training":len(t),"reachable_training":int(reach[t].sum()),"held":len(q),
                             "reachable_held":int(reach[q].sum()),"no_change_posterior":float(post[0,0]),
                             "effective_size":float(1/(post[0]@post[0]))}
        if k==4:
            final=vote(test,reach,x,z,parent,candidates,post[:1])[0]
            last=post[0].copy()
    assert np.array_equal(np.isfinite(total).all(0),known)
    for key,mask in (("overall",known),("early",known & ~late),("later",late)):
        runs=[comparison(y[mask],parent[:n][mask],v[mask]) for v in total]
        ns=[v["net"] for v in runs[1:]]
        r[key]={"real":runs[0],"null_net":ns,"median_null_net":float(np.median(ns))}
    r["changed_test"]=int(np.sum((final>=.5)!=(parent[test]>=.5)))
    r["reachable_test"]=int(reach[test].sum())
    r["candidate"]=(r["overall"]["real"]["net"]>max(0,r["overall"]["median_null_net"])
                    and r["later"]["real"]["net"]>=0 and r["changed_test"]>0)
    path=OUT/"boundary.npz"
    np.savez_compressed(path,ids=ids,reach=reach,threshold=h,known=known,late=late,candidates=candidates,
                        parent=parent,held=total,test=final,weights=last,protocol=r["protocol"])
    r["packet_sha256"]=sha256(path)
    (REPORT/"results.json").write_text(json.dumps(r,indent=2)+"\n")
    print([(k,r[k]["real"]["net"],r[k]["median_null_net"]) for k in ("overall","early","later")],
          "test",r["changed_test"],"eligible",r["candidate"])
    if r["candidate"]:
        p=replay(parent[test],parent[test],final,1.,1e-7)
        np.testing.assert_array_equal(p>=.5,final>=.5)
        freeze(ids[test],parent[test],parent[test],final,p,r,version="rank_first_ancestry_boundary_vote",weight=1.)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
