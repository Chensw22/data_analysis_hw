"""Isolate cross-block dependence between five bill indicators and their positive amounts."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.error_coverage_d04.run import panels
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region

OUT = ART / "shared_bill_factor_d04"
REPORT = ROOT / "reports" / OUT.name
BILLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
WEIGHT = .25
NODES = 15
BATCH = 384
EPOCHS = 30
SEED = 441


def arrays():
    used = ["PassengerId", "Cabin", "HomePlanet", "Destination", "CryoSleep", "VIP", "Age", *BILLS]
    raw = pd.concat([pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=used) for s in ("train", "test")],
                    ignore_index=True)
    ids = raw.PassengerId.to_numpy(str)
    booking = raw.PassengerId.str[:4]
    cabin = raw.Cabin.str.split("/", expand=True)
    cat = raw[["HomePlanet", "Destination", "CryoSleep", "VIP"]].copy().astype("string")
    cat["Deck"], cat["Side"] = cabin[0], cabin[2]
    number = pd.to_numeric(cabin[1]).to_numpy()
    age = raw.Age.to_numpy()
    num = np.column_stack([age, *(np.maximum(0, age-cut) for cut in (13, 26, 45)),
                           number, np.log1p(booking.groupby(booking).transform("size")),
                           np.isnan(age), np.isnan(number)])
    return ids, booking.to_numpy(), cat.fillna("<missing>"), num, raw[BILLS].to_numpy()


def contexts(cat, num, train):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(cat.iloc[train])
    center = np.nanmean(num[train], axis=0)
    scale = np.nanstd(num[train], axis=0).clip(.2)
    x = np.column_stack([np.ones(len(num)), encoder.transform(cat),
                         np.nan_to_num((num-center)/scale).clip(-6, 6)])
    state = dict(category_columns=cat.columns.to_numpy(str), categories=np.array(json.dumps([c.tolist() for c in encoder.categories_])),
                 numeric_center=center, numeric_scale=scale)
    return torch.from_numpy(x.astype(np.float32)), state


def quadrature(order, dtype):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return torch.tensor(nodes*np.sqrt(2), dtype=dtype), torch.tensor(np.log(weights/np.sqrt(np.pi)), dtype=dtype)


class Bills(nn.Module):
    def __init__(self, width, raw, standardized, train, y):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(2, width, 10))
        self.activation = nn.Parameter(torch.full((2, 5), .4))
        self.amount = nn.Parameter(torch.full((2, 5), .25))
        self.raw_sigma = nn.Parameter(torch.full((2, 5), .2))
        with torch.no_grad():
            for cl in (0, 1):
                t = train[y[train] == cl]
                fee = raw[t]
                count = (fee > 0).sum(0)
                frequency = (count + 1) / (np.isfinite(fee).sum(0) + 2)
                self.beta[cl, 0, :5] = torch.as_tensor(logit(frequency))
                self.beta[cl, 0, 5:] = torch.as_tensor(standardized[t].sum(0)/count)
                # Fix a data-derived orientation. The rank-one logistic/normal likelihood then learns all loadings.
                observed = np.isfinite(fee)
                residual = np.where(observed, (fee > 0) - frequency, 0.)
                residual /= residual.std(0).clip(.1)
                _, vec = np.linalg.eigh(residual.T @ residual)
                axis = vec[:, -1]
                self.activation[cl] = torch.as_tensor(axis * np.sign(axis[np.argmax(np.abs(axis))]) * .85)

    def forward(self, x, y, is_known, active, value, log_jac, order=NODES):
        coef = self.beta[y]
        eta, mean = (x.unsqueeze(1) @ coef).squeeze(1).chunk(2, dim=1)
        a, b = self.activation[y], self.amount[y]
        sigma = .16 + F.softplus(self.raw_sigma[y])
        precision = sigma.reciprocal().square() * active
        resid = value - mean
        v = (1 + (b.square() * precision).sum(1)).reciprocal()
        m = v * (b * resid * precision).sum(1)
        # Integrate the diagonal Gaussian amount model with rank-one covariance in closed form.
        amount_ll = -.5 * ((resid.square()*precision).sum(1) - m.square()/v - v.log()
                           + (active*(math.log(2*math.pi) + 2*sigma.log())).sum(1))
        amount_ll += log_jac.sum(1)
        z, w = quadrature(order, x.dtype)
        signs = 2*active - 1
        def log_occurrence(at):
            lin = eta[:, None, :] + at[:, :, None]*a[:, None, :]
            ll = F.logsigmoid(signs[:, None, :]*lin) * is_known[:, None, :]
            return torch.logsumexp(w[None] + ll.sum(2), dim=1)
        prior = log_occurrence(z[None])
        posterior = log_occurrence(m[:, None] + v.sqrt()[:, None]*z[None])
        return torch.stack((amount_ll+prior, amount_ll+posterior), dim=1)

    def shrinkage(self, n):
        return .5 * (self.beta[:,1:].square().sum()/.6**2 + self.activation.square().sum()/1.25**2
                     + self.amount.square().sum()/1.25**2 + self.raw_sigma.square().sum()/2**2)/n


def as_tensor(v):
    return torch.as_tensor(v, dtype=torch.float32)


def fit(tag):
    start = time.monotonic()
    ids, group, cat, num, raw = arrays()
    rid, y, champion, known, _ = load_crossed_region()
    np.testing.assert_array_equal(ids, rid)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        np.testing.assert_array_equal(y, design["y"])
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[-1])
            fold = design["folds"][0, :len(y)]
            t = np.flatnonzero(~design["reserved"][:len(y)] & (fold != k))
            q = np.flatnonzero(known & (fold == k))
            with np.load(ART/f"causilo_four_member_context_d02/{tag}_ordinary.npz") as oracle:
                np.testing.assert_array_equal(t, oracle["train"])
                np.testing.assert_array_equal(q, oracle["query"])
    assert not np.intersect1d(group[t], group[q]).size
    x, schema = contexts(cat, num, t)
    logged = np.log(np.where(raw > 0, raw, 1.))
    positive = raw > 0
    positive_logs = np.where(positive[t], logged[t], np.nan)
    center, std = np.nanmean(positive_logs, axis=0), np.nanstd(positive_logs, axis=0).clip(.25)
    standardized = np.where(positive, (logged-center)/std, 0.)
    log_jac = np.where(positive, -logged-np.log(std), 0.)
    observed, active, value, jac = [as_tensor(v) for v in (np.isfinite(raw), positive, standardized, log_jac)]
    target = torch.as_tensor(y.astype(np.int64))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Bills(x.shape[1], raw, standardized, t, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=.018)
    trace = []
    for epoch in range(EPOCHS):
        cum = 0.
        chunks = np.array_split(rng.permutation(t), math.ceil(len(t)/BATCH))
        for batch in chunks:
            scores = model(x[batch], target[batch], observed[batch], active[batch], value[batch], jac[batch])
            loss = -scores[:, 1].mean() + model.shrinkage(len(t))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            cum += float(loss.detach())*len(batch)
        trace.append(cum/len(t))
    with torch.inference_mode():
        def forecast(order):
            return np.stack([np.concatenate([model(x[qq], torch.full((len(qq),), cl, dtype=torch.long),
                                                        observed[qq], active[qq], value[qq], jac[qq], order).numpy()
                                            for qq in np.array_split(q, math.ceil(len(q)/BATCH))]) for cl in (0,1)], axis=1)
        ll = forecast(NODES).astype(float)
        fine = forecast(31).astype(float)
        # A person with no positive bill has the prior distribution for Z and exactly zero contrast.
        np.testing.assert_array_equal(ll[~positive[q].any(1), :, 0], ll[~positive[q].any(1), :, 1])
        # Full direct numerical integral includes the normals at the original prior nodes. Verify moderate rows in float64.
        idx = q[positive[q].any(1)][:20]
        model.double()
        qq = torch.as_tensor(idx)
        y0 = torch.zeros(len(idx), dtype=torch.long)
        eta, mu = (x[qq].double().unsqueeze(1) @ model.beta[y0]).squeeze(1).chunk(2, dim=1)
        a, b, sigma = model.activation[0], model.amount[0], .16+F.softplus(model.raw_sigma[0])
        z, w = quadrature(101, torch.float64)
        src = z[None, :, None]
        la = (F.logsigmoid((2*active[qq, None]-1)*(eta[:, None]+src*a))*observed[qq, None]).sum(2)
        lb = ((-.5*((value[qq, None]-mu[:, None]-src*b)/sigma).square() - sigma.log() - .5*math.log(2*math.pi))*active[qq, None] + jac[qq, None]).sum(2)
        direct = torch.stack((torch.logsumexp(w+la,1)+torch.logsumexp(w+lb,1),torch.logsumexp(w+la+lb,1)), dim=1)
        alternative = model(x[qq].double(), y0, observed[qq], active[qq], value[qq], jac[qq].double(), 51)
        check = float((alternative-direct).abs().max())
        assert check < 1e-4, check
    delta = np.diff(ll, axis=2)[:,1,0] - np.diff(ll, axis=2)[:,0,0]
    updated = expit(logit(champion[q].clip(1e-7, 1-1e-7)) + WEIGHT*delta)
    updated[delta == 0] = champion[q][delta == 0]
    assert np.isfinite(ll).all() and np.isfinite(updated).all()
    np.savez_compressed(OUT/f"{tag}.npz", ids=ids[q], train=t, train_ids=ids[t], train_y=y[t], query=q,
                        true_y=y[q] if tag != "full" else np.array([], bool), ll=ll, fine_ll=fine, champion=champion[q],
                        delta=delta, candidate=updated, bills=raw[q], amount_center=center, amount_scale=std,
                        trace=trace, seconds=time.monotonic()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                        integral_audit=check, **schema, **{key:w.detach().numpy() for key,w in model.named_parameters()})
    print(tag, len(t), len(q), round(time.monotonic()-start, 1), flush=True)


def assess(folds):
    ids, y, champion, known, _ = load_crossed_region()
    oldrows, hist, recent = panels(ids, y, champion, known)
    previous = np.column_stack([hist, *(p>=.5 for p in recent.values())])
    assert previous.shape[1] == 59
    labels = y[known]
    unanimous = (previous==previous[:,[0]]).all(1)
    missed = np.zeros(len(y), bool)
    mixed = np.zeros(len(y), bool)
    agree = np.zeros(len(y), bool)
    missed[known] = unanimous & (previous[:,0]!=labels)
    mixed[known] = oldrows.cohort.to_numpy()=="mixed_spending"
    agree[known] = unanimous
    assert missed.sum()==472 and (missed & mixed).sum()==232
    tables = {}
    allv = []
    for fold in folds:
        tag = f"fold{fold}"
        path = OUT/f"{tag}.npz"
        with np.load(path) as z:
            q=z["query"]
            np.testing.assert_array_equal(y[q], z["true_y"])
            np.testing.assert_array_equal(ids[q], z["ids"])
            np.testing.assert_array_equal(champion[q], z["champion"])
            ll, fine = z["ll"],z["fine_ll"]
            dif = ll[:,:,1] - ll[:,:,0]
            delta = dif[:,1]-dif[:,0]
            np.testing.assert_array_equal(delta,z["delta"])
            pred = expit(logit(champion[q].clip(1e-7,1-1e-7)) + WEIGHT*delta)
            pred[delta==0]=champion[q][delta==0]
            np.testing.assert_array_equal(pred,z["candidate"])
            true_class = y[q].astype(int)
            positions = np.arange(len(q))
            row = np.column_stack((q, true_class, champion[q], pred, dif[positions,true_class],
                                   ll[positions,true_class,0], dif[positions,1-true_class]))
            allv.append(row)
            tables[tag]=dict(seconds=float(z["seconds"]),peak_mib=float(z["peak_mib"]),sha256=sha256(path),
                    held_real_class_mean_density_gain=float(row[:,4].mean()),
                    integration_check_max_abs=float(z["integral_audit"]),
                    finer_nodes_max_abs_delta=float(np.max(np.abs(delta - (fine[:,1,1]-fine[:,1,0]-fine[:,0,1]+fine[:,0,0])))),
                    finer_nodes_changed_actions=int(np.sum((logit(champion[q].clip(1e-7,1-1e-7))+WEIGHT*(fine[:,1,1]-fine[:,1,0]-fine[:,0,1]+fine[:,0,0])>=0)!=(pred>=.5))),
                    scores=comparison(y[q],champion[q],pred))
    rows=np.concatenate(allv)
    idx, label=rows[:,0].astype(int),rows[:,1].astype(int)
    assert len(idx)==len(np.unique(idx))
    sub={}
    for name,mask in (("all",np.ones(len(idx),bool)),("mixed",mixed[idx]),("unanimous",agree[idx]),("unanimous_mixed",agree[idx]&mixed[idx])):
        sub[name]=comparison(label[mask],rows[mask,2],rows[mask,3]) | dict(
            mean_true_class_bill_log_density_gain=float(rows[mask,4].mean()),
            mean_true_class_independent_log_density=float(rows[mask,5].mean()),
            mean_true_class_shared_log_density=float((rows[mask,4]+rows[mask,5]).mean()),
            mean_wrong_class_bill_log_density_gain=float(rows[mask,6].mean()),
            mean_change_in_log_odds_toward_truth=float(WEIGHT*(rows[mask,4]-rows[mask,6]).mean()),
            historic_unanimous_errors=int(missed[idx][mask].sum()),
            repaired_historic_unanimous_errors=int(np.sum(missed[idx][mask]&((rows[mask,3]>=.5)==label[mask]))))
    passes=sub["all"]["net"]>0 and sub["all"]["mean_true_class_bill_log_density_gain"]>0
    report=dict(parent=59326492, folds=tables, pooled=sub, passes=passes, weight=WEIGHT,
                gate="After folds 4 and 0 expand only with positive pooled net on 59326492 and positive pooled observed-class bill log-density difference. Same criteria at five folds, with remaining three folds reported separately.")
    (REPORT/("pilot.json" if len(folds)==2 else "five.json")).write_text(json.dumps(report,indent=2)+"\n")
    print(sub["all"], flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["fold","full","pilot","assess"])
    parser.add_argument("--fold",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.action in ("fold","full"):
            fit(f"fold{args.fold}" if args.action=="fold" else "full")
        else:
            assess((4,0) if args.action=="pilot" else (4,0,1,2,3))
