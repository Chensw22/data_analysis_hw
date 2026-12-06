"""Boost fifteen-field passenger utilities under an exact fixed-count query likelihood."""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.cross_booking_count_boost_d06.likelihood import ListObjective, self_check
from experiments.frozen_export_inventory_d06.audit import inventory, decisions
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission

OUT = ROOT / "artifacts/cross_booking_count_boost_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
ARMS = ("point", "exact", "softmax", "sham")
CATS = ("HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side")
PARAM = dict(metric="None", learning_rate=.04, max_depth=5, num_leaves=15, min_data_in_leaf=35,
             lambda_l2=5., num_threads=1, verbosity=-1, deterministic=True, force_col_wise=True,
             feature_fraction=1., bagging_fraction=1., seed=68030)


def odds(p):
    return logit(np.clip(p, 1e-7, 1.-1e-7))


def order_roles(rows, groups, count, seed):
    bookings = np.random.default_rng(seed).permutation(np.unique(groups[rows]))
    return [rows[np.isin(groups[rows], b)] for b in np.array_split(bookings, count)]


def make_lists(rows, risk, groups):
    """Assign each row once. Deferred booking siblings lead the next list."""
    queue = deque(rows[np.argsort(risk[rows], kind="stable")].tolist())
    lists = []
    while queue:
        held, selected, seen = [], [], set()
        while queue and len(selected) < 8:
            row = queue.popleft()
            if groups[row] in seen:
                held.append(row)
            else:
                selected.append(row)
                seen.add(groups[row])
        queue.extendleft(reversed(held))
        lists.append(np.asarray(selected, dtype=int))
    np.testing.assert_array_equal(np.sort(np.concatenate(lists)), np.sort(rows))
    return lists


def frame_for(x, fit):
    data = x.copy()
    for column in CATS:
        value = data[column].fillna("?")
        data[column] = pd.Categorical(value, categories=np.unique(value.iloc[fit]))
    assert data.shape[1] == 15
    return data


def teacher_scores(x, y, fit, inner, ask):
    risk = np.full(len(x), np.nan)
    external = []
    for bank in inner:
        t = np.setdiff1d(fit, bank)
        model = lgb.train(dict(PARAM, objective="binary"), lgb.Dataset(x.iloc[t], label=y[t]), num_boost_round=200)
        risk[bank] = model.predict(x.iloc[bank], num_threads=1)
        external.append(model.predict(x.iloc[ask], num_threads=1))
    risk[ask] = np.mean(external, axis=0)
    assert np.isfinite(risk[np.r_[fit, ask]]).all()
    return risk


def calibrate(z, u, y):
    n = len(y)
    a = np.column_stack([z, u])
    mean, std = a[:n].mean(0), a[:n].std(0).clip(.1)
    x = np.column_stack([np.ones(len(z)), (a-mean)/std])
    offset = z + u
    penalty = np.array([1., 8., 8.])
    design = x[:n]
    def value(b):
        prediction = offset[:n] + design @ b
        return np.logaddexp(0., np.where(y, -prediction, prediction)).sum() + .5*(penalty*b)@b
    beta = np.zeros(3)
    for _ in range(35):
        prediction = expit(offset[:n] + design @ beta)
        gradient = design.T @ (prediction - y) + penalty*beta
        curvature = design.T @ ((prediction*(1.-prediction))[:, None]*design) + np.diag(penalty)
        step = np.linalg.solve(curvature, gradient)
        if np.max(np.abs(step)) < 1e-9:
            break
        rate = 1.
        previous = value(beta)
        while value(beta-rate*step) > previous + 1e-12:
            rate *= .5
            assert rate > 1e-8
        beta -= rate*step
    gradient = design.T @ (expit(offset[:n] + design @ beta)-y) + penalty*beta
    assert np.max(np.abs(gradient)) < 2e-6
    return offset + x@beta, np.r_[mean, std, beta]


def group_numbers(lists, size):
    which = np.full(size, -1, dtype=int)
    for k, ix in enumerate(lists):
        assert (which[ix] == -1).all()
        which[ix] = k
    return which


def fit_pack(tag, x, y, groups, ids):
    t, q = get_rows(tag)
    assert t.max() < len(y) and not np.intersect1d(groups[t], groups[q]).size
    roles = order_roles(t, groups, 5, 68031)
    cal = roles[0]
    fit = np.sort(np.concatenate(roles[1:]))
    inner = order_roles(fit, groups, 3, 68032)
    ask = np.r_[cal, q]
    x = frame_for(x, fit)
    risk = teacher_scores(x, y, fit, inner, ask)
    lists = [v for b in inner for v in make_lists(b, risk, groups)]
    matched = [v for v in lists if 0 < y[v].sum() < len(v)]
    train = np.concatenate(matched)
    loc = np.arange(len(train))
    sizes = np.array([len(v) for v in matched])
    local = np.split(loc, np.cumsum(sizes)[:-1])
    np.testing.assert_array_equal(y[train], np.concatenate([y[b] for b in matched]))
    target = y[train]
    rng = np.random.default_rng(68033)
    fake = np.concatenate([rng.permutation(target[ix]) for ix in local])
    real, null = ListObjective(local, target), ListObjective(local, fake)
    assert real.row_count == null.row_count == len(train) and real.group_count == null.group_count == len(local)
    hessian = np.full(len(train), .25)
    ztrain, zask = odds(risk[train]), odds(risk[ask])
    values, calibrated, params = [], [], []
    for arm in ARMS:
        loss = null if arm == "sham" else real
        def gradient(raw, data):
            assert len(raw) == len(train)
            return loss.gradient(ztrain+raw, arm), hessian
        ds = lgb.Dataset(x.iloc[train], label=loss.target)
        model = lgb.train(dict(PARAM, objective=gradient), ds, num_boost_round=220)
        u = model.predict(x.iloc[ask], raw_score=True, num_threads=1)
        np.testing.assert_allclose(u, model.predict(x.iloc[ask[::-1]], raw_score=True, num_threads=1)[::-1], rtol=0, atol=0)
        logits, coef = calibrate(zask, u, y[cal])
        values.append(u); calibrated.append(logits); params.append(coef)
    bank = group_numbers(inner, len(x))
    group = group_numbers(lists, len(x))
    spans = np.array([np.ptp(risk[l]) for l in lists])
    path = OUT / f"{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, fit=fit, cal=cal, group=group[fit], bank=bank[fit],
                        train=train, fake=fake, risk_fit=risk[fit], risk_ask=risk[ask], ids=ids[ask], train_ids=ids[train],
                        fit_labels=y[fit], cal_labels=y[cal], raw=values, calibrated=calibrated, params=params, arms=ARMS,
                        protocol=sha256(PROTOCOL), risk_span_percentiles=np.quantile(spans,[.5,.9,.99,1.]))
    tmp.replace(path)


def replay(tag, x, y, groups, ids):
    t, q = get_rows(tag)
    path = OUT / f"{tag}.npz"
    if not path.is_file():
        fit_pack(tag, x, y, groups, ids)
    with np.load(path) as z:
        fit, cal = z["fit"], z["cal"]
        roles = order_roles(t, groups, 5, 68031)
        np.testing.assert_array_equal(cal, roles[0])
        np.testing.assert_array_equal(fit, np.sort(np.concatenate(roles[1:])))
        ask = np.r_[cal, q]
        for key, expected in (("q", q), ("t", t), ("ids", ids[ask]), ("fit_labels", y[fit]), ("cal_labels", y[cal]),
                              ("arms", ARMS), ("protocol", sha256(PROTOCOL))):
            np.testing.assert_array_equal(z[key], expected)
        assert not (set(groups[fit]) & set(groups[cal]) or set(groups[t]) & set(groups[q]))
        inner = order_roles(fit, groups, 3, 68032)
        risk = np.full(len(x), np.nan)
        risk[fit], risk[ask] = z["risk_fit"], z["risk_ask"]
        lists = [v for b in inner for v in make_lists(b, risk, groups)]
        np.testing.assert_array_equal(group_numbers(lists, len(x))[fit], z["group"])
        np.testing.assert_array_equal(group_numbers(inner, len(x))[fit], z["bank"])
        matched = [v for v in lists if 0 < y[v].sum() < len(v)]
        train = np.concatenate(matched)
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["train_ids"], ids[train])
        rng = np.random.default_rng(68033)
        np.testing.assert_array_equal(z["fake"], np.concatenate([rng.permutation(y[v]) for v in matched]))
        for group in lists:
            assert len(np.unique(groups[group])) == len(group)
        v = np.stack([calibrate(odds(risk[ask]), row, y[cal])[0] for row in z["raw"]])
        np.testing.assert_allclose(v, z["calibrated"], atol=1e-10, rtol=0)
        v = v[:, len(cal):]
        info = dict(sha256=sha256(path), training=len(t), fit=len(fit), calibration=len(cal), held=len(q), lists=len(lists),
                    mixed=len(matched), informative_rows=len(train), permuted_label_changes=int((z["fake"]!=y[train]).sum()),
                    risk_span_percentiles=z["risk_span_percentiles"].tolist())
        if tag != "full":
            query = make_lists(np.arange(len(q)), risk[q], groups[q])
            chk = ListObjective(query, y[q])
            info.update(query_informative_lists=chk.group_count, query_informative_rows=chk.row_count,
                        query_nll_sum=[chk.nll(s) for s in v])
        return q, v, info


def transfer(base, z):
    return expit(odds(base)[None] + .25*(z-z[0]))


def evaluate(tag, x, y, groups, ids, members, known, late):
    base = np.full(len(y), np.nan)
    raw = np.full((4,len(y)), np.nan)
    records = {}
    def scores(q):
        moved = transfer(base[q], raw[:, q])
        return {arm: {"native":comparison(y[q],expit(raw[0,q]),expit(raw[k,q])),
                      "transfer":comparison(y[q],base[q],moved[k])} for k,arm in enumerate(ARMS)}
    for k in (4,0,1,2,3):
        name = f"{tag}{k}"
        q, v, info = replay(name, x, y, groups, ids)
        assert not np.isfinite(base[q]).any()
        r = references(name, ids, y, members.mean(0))
        base[q] = r["scored" if tag == "fold" else "four_model"]
        raw[:,q] = v
        info["scores"] = scores(q)
        records[name] = info
        print(name, [info["scores"][k]["transfer"]["net"] for k in ARMS], flush=True)
    rows = np.flatnonzero(np.isfinite(base))
    np.testing.assert_array_equal(rows, np.flatnonzero(known) if tag == "fold" else np.arange(len(y)))
    group_loss = np.sum([i["query_nll_sum"] for i in records.values()], axis=0)
    counts = sum(i["query_informative_lists"] for i in records.values())
    return dict(folds=records, overall=scores(rows), late=scores(np.flatnonzero(late)),
                query_informative_lists=counts, held_nll_per_informative_list=dict(zip(ARMS,(group_loss/counts).tolist())))


def main():
    x,y,g,ids = load_manifest()
    other, truth, members, known, late = load_members()
    np.testing.assert_array_equal(ids,other); np.testing.assert_array_equal(y,truth)
    assert lgb.__version__ == "4.7.0"
    report = dict(protocol=sha256(PROTOCOL), parents=MEMBERS, engine=lgb.__version__,
                  independent_gradient_max_error=self_check(), columns=list(x))
    for kind, name in (("historical","fold"), ("repartitioned","alt")):
        report[kind] = evaluate(name,x,y,g,ids,members,known,late)
    hist, alt = report["historical"], report["repartitioned"]
    gain = lambda role, arm: role["overall"][arm]["transfer"]["net"]
    eligible = (gain(hist,"exact")>max(0,gain(hist,"sham"),gain(hist,"softmax")) and
                gain(alt,"exact")>max(0,gain(alt,"sham")) and hist["late"]["exact"]["transfer"]["net"]>=0 and
                any(part["held_nll_per_informative_list"]["exact"]<part["held_nll_per_informative_list"]["point"]
                    for part in (hist,alt)))
    report["eligible"] = bool(eligible)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("pooled", [[gain(role,a) for a in ARMS] for role in (hist,alt)], "eligible",eligible,flush=True)
    if eligible:
        q,z,info = replay("full",x,y,g,ids)
        base = members.mean(0)[q]
        p = transfer(base,z)[1]
        manual = (base/(1-base))*np.exp(.25*(z[1]-z[0]))
        np.testing.assert_allclose(p,manual/(1+manual),atol=2e-15,rtol=0)
        hard = p>=.5
        _,previous = inventory(ids[q],datetime.now(timezone.utc))
        info["previous_receipts"] = previous.get(hashlib.sha256(hard.astype(np.uint8).tobytes()).hexdigest(),[])
        info["matches_local"] = [f.parent.name for f in (ROOT/"artifacts").glob("proposal_*/submission.csv")
                                 if np.array_equal(hard,decisions(f,ids[q]))]
        info["changes"] = int((hard!=(base>=.5)).sum())
        if info["changes"] and not info["matches_local"] and not info["previous_receipts"]:
            csv = OUT/"submission.csv"
            pd.DataFrame({"PassengerId":ids[q],"Transported":hard}).to_csv(csv,index=False)
            info["file"] = validate_submission(csv,ROOT/"data/official/test.csv")
        (REPORT/"full.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
