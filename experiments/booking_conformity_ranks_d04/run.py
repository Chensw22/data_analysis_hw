"""Measure class-conditional local spacing using separate donor, calibration and readout bookings."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_label_sensitive

OUT = ART/"booking_conformity_ranks_d04"
REPORT = ROOT/"reports"/OUT.name


def representatives(rows, groups, rng):
    shuffled = rng.permutation(rows)
    _, first = np.unique(groups[shuffled], return_index=True)
    return shuffled[first]


def spacing(z, donors, y, ask):
    scores = []
    for label in (0, 1):
        s = donors[y[donors] == label]
        cloud = z[s]
        tree = cKDTree(cloud)
        # The ninth neighbor of a donor includes its own zero distance.
        donor_radius = tree.query(cloud, k=9)[0][:,-1]
        dist, nn = tree.query(z[ask], k=8)
        local = np.median(donor_radius[nn], axis=1)
        scores.append(np.log((dist[:,-1] + 1e-6)/(local + 1e-6)))
    neighborhood = cKDTree(z[donors]).query(z[ask], k=32)[1]
    baseline = (y[donors][neighborhood].sum(axis=1) + .5)/33.
    return np.column_stack(scores), logit(baseline)


def rank_features(cal, ask, cal_labels, cal_state, ask_state):
    result = np.empty_like(ask)
    for label in (0,1):
        global_mask = cal_labels == label
        for state in np.unique(ask_state):
            mask = global_mask & (cal_state == state)
            if mask.sum() < 24:
                mask = global_mask
            null = np.sort(cal[mask,label])
            selected = ask_state == state
            # Upper-tail ranks include ties, with a pseudo-observation for the query.
            result[selected,label] = (1+len(null)-np.searchsorted(null,ask[selected,label],side="left"))/(len(null)+1)
    assert np.isfinite(result).all() and np.all((result>0)&(result<=1))
    return np.column_stack([np.ones(len(ask)), np.log(result)])


def readout(z, offset, labels, count):
    fit = z[:count]
    def loss(b):
        eta = offset[:count]+fit@b
        return np.sum(np.logaddexp(0,eta)-labels*eta) + 2.*(b@b), fit.T@(expit(eta)-labels) + 4.*b
    result = minimize(loss,np.zeros(fit.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":140,"ftol":1e-13})
    assert result.success
    return expit(offset[count:]+z[count:]@result.x)


def forecast(tag, ids, y, states, *, reverse_roles=False):
    file = ART/"tabicl_hierarchical_regions_d04"/f"{tag}_geometry.npz"
    source = ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz"
    with np.load(file) as g:
        train,q,anchor,coords = g["train"],g["q"],g["anchor"],g["coords"]
        assert g["source_hash"].item() == sha256(source)
    z = np.full((len(ids),coords.shape[1]),np.nan)
    z[np.r_[train,q]] = coords
    groups = np.array([s[:4] for s in ids])
    rng = np.random.default_rng(441)
    donors = representatives(anchor,groups,rng)
    available = train[~np.isin(groups[train],groups[anchor])]
    held = rng.permutation(representatives(available,groups,rng))
    cal, fit = np.array_split(held,2)
    if reverse_roles:
        cal,fit = fit,cal
    for a,b in ((q,train),(donors,cal),(cal,fit),(donors,fit)):
        assert not np.isin(groups[a],groups[b]).any()
    ask = np.r_[cal,fit,q]
    s, offsets = spacing(z,donors,y,ask)
    real = y[cal]
    placebo = real.copy()
    for state in np.unique(states[cal]):
        selected = states[cal] == state
        placebo[selected] = rng.permutation(real[selected])
    out=[]
    for targets in (real,placebo):
        values = rank_features(s[:len(cal)],s[len(cal):],targets,states[cal],states[ask[len(cal):]])
        out.append(readout(values,offsets[len(cal):],y[fit],len(fit)))
    path = OUT/(f"{tag}_reversed.npz" if reverse_roles else f"{tag}.npz")
    np.savez_compressed(path,q=q,ids=ids[q],donors=ids[donors],calibration=ids[cal],readout=ids[fit],
                        real=out[0],control=out[1],geometry=sha256(file))
    return q,out[0],out[1],dict(donor_bookings=len(donors),calibration_bookings=len(cal),readout_bookings=len(fit),
                               displaced_calibration_labels=int(np.sum(real!=placebo)))


def main():
    ids,y,champ,known,later = load_label_sensitive()
    df = pd.concat([pd.read_csv(ROOT / f"data/raw/{s}.csv",usecols=["PassengerId","HomePlanet","CryoSleep"])
                    for s in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(df.PassengerId,ids)
    states = (df.HomePlanet.fillna("?")+"/"+df.CryoSleep.map({True:"S",False:"A"}).fillna("?")).to_numpy(str)
    n = len(y)
    oof = np.full((3,n),np.nan)
    report = dict(reference=59334900, folds={},
                  method="Choose one representative per training booking in each role. Use the native encoder anchors as class-labeled donors and split all other training bookings equally between calibration and fitting a readout. For each hypothetical outcome, normalize the eighth-donor distance by those donors' own local spacing. Rank both spacings against class-matched calibration observations within home planet and sleep state, pooling sparse cells. Fit both tail ranks as features on top of the identical 32-donor voting offset. Control permutes only the calibration labels within planet and sleep state and refits the readout. Transfer a quarter of the real-versus-control log-odds difference.",
                  gate="Require positive native and transferred five-fold accuracy and a nonnegative late fold or three positive folds.")
    for k in (4,0,1,2,3,"full"):
        tag = "full" if k=="full" else f"fold{k}"
        q,real,control,counts = forecast(tag,ids,y,states)
        score = replay(champ[q],control,real,.25,1e-7)
        if k=="full":
            report["changed_vs_59334900"] = int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],control,real,score,report,version="rank_first_booking_conformity_ranks",weight=.25)
            return
        oof[:,q]=[score,real,control]
        obs=np.isfinite(oof[0])
        report["folds"][k] = dict(counts,delta=comparison(y[q],champ[q],score))
        report["all"] = comparison(y[obs],champ[:n][obs],oof[0,obs])
        report["native"] = comparison(y[obs],oof[2,obs],oof[1,obs])
        report["later"] = comparison(y[later],champ[:n][later],oof[0,later])
        if k==3:
            np.testing.assert_array_equal(known,obs)
            positive=sum(f["delta"]["net"]>0 for f in report["folds"].values())
            ok=min(report[v]["net"] for v in ("all","native"))>0 and (report["later"]["net"]>=0 or positive>=3)
            report["status"] = "eligible" if ok else "retired"
            (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
            print(report["all"]["net"],report["native"]["net"],report["status"],flush=True)
            if not ok:
                return


if __name__=="__main__":
    for directory in (OUT,REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
