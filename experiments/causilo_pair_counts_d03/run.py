"""Compare marginal, joint, and count/identity Causilo predictions for two-person bookings."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from scored_context_incumbent import load_four_member

OUT = ROOT / "reports/causilo_pair_counts_d03"
MAX_ORDERS = 512
CLIP = 1e-7


def features(x, pairs):
    oriented = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
    fields = [x.iloc[oriented[:, person]].reset_index(drop=True).add_prefix(f"p{person}_")
              for person in (0, 1)]
    result = pd.concat(fields, axis=1)
    assert result.shape == (len(oriented), 30)
    return result, oriented


def predict(model, fit_x, target, query_x, classes):
    model.fit(fit_x, target)
    np.testing.assert_array_equal(model.classes_, np.arange(classes))
    prob = model.predict_proba(query_x).astype(float)
    assert np.isfinite(prob).all() and (prob >= 0).all()
    np.testing.assert_allclose(prob.sum(axis=1), 1., atol=2e-6)
    return prob.reshape(2, len(query_x)//2, classes)


def metrics(base, after, y):
    changed = (base >= .5) != (after >= .5)
    correct = (after >= .5) == y
    fixed = int((correct & changed).sum())
    harmed = int((~correct & changed).sum())
    return dict(rows=len(y), correct=int(correct.sum()), fixed=fixed, harmed=harmed, net=fixed-harmed,
                log_loss=float(-np.log(np.where(y, after, 1-after).clip(CLIP, 1.)).mean()))


def shift(parent, a, new):
    lp, la, ln = (logit(np.clip(p, CLIP, 1.-CLIP)) for p in (parent, a, new))
    return expit(lp + .5 * (ln - la))


def all_predictions(a, b, count, identity):
    marginal = a[..., 1].T
    joint = .5 * (b[0] + b[1][:,[0,2,1,3]])
    joint_margins = np.column_stack((joint[:,2]+joint[:,3], joint[:,1]+joint[:,3]))
    counts = count.mean(axis=0)
    identity = identity[:,:,1].T
    identity = identity / identity.sum(axis=1, keepdims=True)
    count_margins = counts[:,2,None] + counts[:,1,None] * identity
    np.testing.assert_allclose(count_margins.sum(axis=1), counts[:,1]+2*counts[:,2], atol=1e-8)
    return marginal, joint_margins, count_margins


def fold_predictions(k, model, x, y, group, pairs, fold, reserved, known, later, top):
    n = len(y)
    training = (fold != k) & ~reserved
    wanted = later if k == 4 else known & (fold == k)
    train = pairs[training[pairs].all(axis=1)]
    query = pairs[wanted[pairs].any(axis=1)]
    assert (fold[query] == k).all()
    available = len(train)
    if available > MAX_ORDERS:
        choice = np.random.default_rng(9551+k).choice(available, MAX_ORDERS, replace=False)
        train = train[np.sort(choice)]
    assert not np.intersect1d(group[train], group[query]).size
    tr, oriented = features(x, train)
    ask, _ = features(x, query)
    labels = y[oriented]
    mixed = labels[:,0] != labels[:,1]
    a = predict(model, tr, labels[:,0], ask, 2)
    b = predict(model, tr, labels[:,0]*2+labels[:,1], ask, 4)
    count = predict(model, tr, labels.sum(axis=1), ask, 3)
    identity = predict(model, tr[mixed], labels[mixed,0], ask, 2)
    p = all_predictions(a,b,count,identity)
    reverse = all_predictions(a[::-1],b[::-1],count[::-1],identity[::-1])
    for direct, flipped in zip(p, reverse, strict=True):
        np.testing.assert_allclose(direct, flipped[:,::-1], atol=1e-8, rtol=0)
    evaluated = wanted[query]
    rows = query[evaluated]
    assert n > rows.max() and known[rows].all()
    pa, pb, pc = [v[evaluated] for v in p]
    base = top[rows]
    tb, tc = shift(base,pa,pb), shift(base,pa,pc)
    pred = dict(a=pa,b=pb,c=pc,top=base,b_transfer=tb,c_transfer=tc)
    np.savez_compressed(OUT / f"fold{k}.npz", train=train, query=query, evaluated=evaluated, rows=rows, y=y[rows],
                        directed_a=a, directed_b=b, directed_count=count, directed_identity=identity, **pred)
    res = dict(available_training_orders=available, selected_training_orders=len(train), training_mixed_orders=int(mixed.sum()//2),
               query_orders=len(query), evaluated_rows=len(rows), unscored_partner_rows=int((~evaluated).sum()),
               a=metrics(pa,pa,y[rows]), b_vs_a=metrics(pa,pb,y[rows]), c_vs_a=metrics(pa,pc,y[rows]),
               c_vs_b=metrics(pb,pc,y[rows]), top=metrics(base,base,y[rows]), b_transfer=metrics(base,tb,y[rows]),
               c_transfer=metrics(base,tc,y[rows]), c_vs_b_transfer=metrics(tb,tc,y[rows]))
    print(k, "passengers", len(rows), "C-A on incumbent", res["c_transfer"], flush=True)
    return res


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, group, ids = load_manifest()
    matched, truth, top, known, later = load_four_member()
    np.testing.assert_array_equal(ids, matched)
    np.testing.assert_array_equal(y, truth)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["group"], group)
        fold, reserved = z["folds"][0,:len(y)], z["reserved"][:len(y)]
    unique_group, totals = np.unique(group, return_counts=True)
    pairs = np.array([np.flatnonzero(group == g) for g in unique_group[totals == 2]])
    assert ((pairs < len(y)).all(axis=1) | (pairs >= len(y)).all(axis=1)).all()
    pairs = pairs[(pairs < len(y)).all(axis=1)]
    model = model_factory("causilo")()
    model.set_params(max_context=1024)
    report = dict(reference=59260190, checkpoint="Causilo 1.5 Light", cpu_threads=2,
                  max_context=1024, whole_training_orders_cap=MAX_ORDERS, training_sampler_seed="9551+fold",
                  target="Each ordered row contains the same 15 features for each passenger, covering both orders. "
                         "A predicts the first marginal. B predicts states 00/01/10/11, reverses the second order's "
                         "joint distribution, averages, and marginalizes. C averages ordered count probabilities and "
                         "normalizes the two positive first-person identity probabilities conditional on count=1. "
                         "Transfer one half of B-A or C-A in log odds to 59260190; other passengers keep their score.",
                  continuation="Expand to three additional folds if C's transfer has positive pooled net fixes and "
                               "neither of the two initial folds loses net correct predictions.",
                  folds={})
    for k in (4,0,1,2,3):
        if k == 1:
            initial = [v["c_transfer"]["net"] for v in report["folds"].values()]
            if min(initial) < 0 or sum(initial) <= 0:
                break
        report["folds"][str(k)] = fold_predictions(k,model,x,y,group,pairs,fold,reserved,known,later,top)
        (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
