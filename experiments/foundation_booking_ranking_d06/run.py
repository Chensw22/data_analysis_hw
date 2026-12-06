"""Transfer capacity-driven relative order improvements at a fixed predicted class count."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.booking_shared_shock_d06.run import fields
from experiments.booking_stable_frontier_d06.run import metrics
from experiments.foundation_scale_agreement_d05.run import FAMILIES, small, large
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/foundation_booking_ranking_d06"
REPORT = ROOT / "reports" / OUT.name


def odds(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def data(tag, ids, y):
    _, q, s, src = small.design(tag, ids, y)
    base, delta, sources = [], [], {}
    for name in FAMILIES:
        path = small.OUT / f"{name}_{tag}.npz"
        with np.load(path) as z:
            for k, v in (
                ("ids", ids[q]),
                ("q", q),
                ("s", s),
                ("labels", y[s]),
                ("source", sha256(src)),
                ("protocol", sha256(small.REPORT / "protocol.json")),
            ):
                np.testing.assert_array_equal(z[k], v)
            a = odds(z["p"])
        b = odds(large.load(name, tag, ids, y))
        base.append(a)
        delta.append(b - a)
        sources[name] = [sha256(path), sha256(large.OUT / f"{name}_{tag}.npz")]
    return q, np.column_stack(base), np.column_stack(delta), sources


def pairs(p, grp, states):
    left, right = [], []
    for state in np.unique(states):
        ix = np.flatnonzero(states == state)
        idx = ix[np.argsort(p[ix], kind="stable")]
        for shift in range(1, min(len(idx), 17)):
            a, b = idx[:-shift], idx[shift:]
            keep = grp[a] != grp[b]
            left.append(a[keep])
            right.append(b[keep])
    if not left:
        return np.array([], int), np.array([], int)
    return np.concatenate(left), np.concatenate(right)


def fit(x, off, y, a, b):
    mixed = y[a] != y[b]
    dx = x[b[mixed]] - x[a[mixed]]
    base = off[b[mixed]] - off[a[mixed]]
    label = y[b[mixed]]
    if not len(label):
        return np.zeros(x.shape[1])

    def objective(beta):
        u = base + dx @ beta
        loss = np.logaddexp(0, u).sum() - label @ u
        return loss / 16 + 6 * (beta @ beta), dx.T @ (expit(u) - label) / 16 + 12 * beta

    opt = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-13, maxiter=150),
    )
    assert opt.success, opt.message
    return opt.x


def utilities(p, weak, change, y, groups, cells, tr, q, seed):
    x = np.column_stack((p, weak))
    a, b = pairs(p[tr], groups[tr], cells[tr])
    a, b = tr[a], tr[b]
    old = fit(x, p, y, a, b)
    rng = np.random.default_rng(seed)
    bins = np.searchsorted(np.quantile(p[tr], [0.2, 0.4, 0.6, 0.8]), p[tr])
    strata = 5 * cells[tr] + bins
    donor = np.arange(len(tr))
    for cell in np.unique(strata):
        ix = np.flatnonzero(strata == cell)
        donor[ix] = rng.permutation(ix)
    loc = np.column_stack((x[q], change[q]))
    baseline = p[q] + x[q] @ old
    moved = []
    for shuffled in (False, True):
        d = change.copy()
        if shuffled:
            d[tr] = change[tr[donor]]
        beta = fit(np.column_stack((x, d)), p, y, a, b)
        moved.append(p[q] + 0.25 * (p[q] + loc @ beta - baseline))
    return np.stack(moved)


def assign(prior, utility, states, ids):
    initial = prior >= 0
    pred = np.zeros(len(prior), bool)
    for state in np.unique(states):
        rows = np.flatnonzero(states == state)
        count = int(initial[rows].sum())
        order = np.lexsort((ids[rows], -prior[rows], -utility[rows]))
        pred[rows[order[:count]]] = True
        assert pred[rows].sum() == count
    return pred


def verify():
    from itertools import combinations

    rng = np.random.default_rng(781)
    for _ in range(5):
        p, u = rng.normal(size=(2, 9))
        c = np.arange(len(p)) % 2
        ids = np.arange(len(p))
        pred = assign(p, u, c, ids)
        np.testing.assert_array_equal(assign(p, p, c, ids), p >= 0)
        for state in np.unique(c):
            rows = np.flatnonzero(c == state)
            m = (p[rows] >= 0).sum()
            optimum = max(sum(u[i] for i in subset) for subset in combinations(rows, m))
            np.testing.assert_allclose(u[rows[pred[rows]]].sum(), optimum, atol=1e-12)


def main():
    verify()
    ids, y, members, known, late = load_members()
    center = members.mean(0)
    raw, _ = fields(ids)
    from experiments.replicated_exclusion_d05.run import states

    _, cells = np.unique(
        np.char.add(states(ids), np.where(raw[:, 3] > 0, "/paid", "/unpaid")),
        return_inverse=True,
    )
    groups = ids.astype("U4")
    report = dict(protocol=sha256(REPORT / "protocol.json"), seeds={})
    for seed in (1511, 9323):
        vote = np.zeros((2, 2, len(y)), bool)
        seen = np.zeros(len(y), bool)
        edge_counts = np.zeros((3, 2), int)
        hashes = {}
        for k in range(5):
            tag = f"fold{k}"
            q, weak, d, source = data(tag, ids, y)
            risk = odds(center[q])
            local = GroupKFold(3, shuffle=True, random_state=seed + k)
            held = np.full((2, len(q)), np.nan)
            roles = np.full(len(q), -1)
            for j, (tr, test) in enumerate(local.split(q, groups=groups[q])):
                assert not np.isin(groups[q[tr]], groups[q[test]]).any()
                u = utilities(
                    risk,
                    weak,
                    d,
                    y[q],
                    groups[q],
                    cells[q],
                    tr,
                    test,
                    seed + 59 * k + 7 * j,
                )
                ix = q[test]
                for m, v in enumerate(u):
                    vote[0, m, ix] = assign(risk[test], v, cells[ix], ids[ix])
                    vote[1, m, ix] = v >= 0
                held[:, test] = u
                roles[test] = j
                a, b = pairs(risk[test], groups[ix], cells[ix])
                mixed = y[ix[a]] != y[ix[b]]
                a, b = a[mixed], b[mixed]
                for m, v in enumerate((risk[test], *u)):
                    edge_counts[m] += [((v[b] > v[a]) == y[ix[b]]).sum(), len(a)]
            assert np.isfinite(held).all() and (roles >= 0).all() and not seen[q].any()
            seen[q] = True
            path = OUT / f"{seed}_{tag}.npz"
            np.savez_compressed(
                path,
                ids=ids[q],
                q=q,
                roles=roles,
                base=risk,
                utility=held,
                prediction=vote[:, :, q],
                cells=cells[q],
                sources=json.dumps(source, sort_keys=True),
            )
            hashes[tag] = sha256(path)
        np.testing.assert_array_equal(known, seen)
        result = dict(files=hashes, held_pair_correct_and_total=edge_counts.tolist())
        for name, v in zip(("fixed_count", "absolute_threshold"), vote, strict=True):
            result[name] = {
                lab: metrics(y[ix], center[ix], v[:, ix])
                for lab, ix in (
                    ("overall", np.flatnonzero(known)),
                    ("later", np.flatnonzero(late)),
                )
            }
        d = result["fixed_count"]["overall"]
        result["positive"] = (
            d["real"]["net"] > max(0, d["sham"]["net"])
            and result["fixed_count"]["later"]["real"]["net"] >= 0
        )
        report["seeds"][str(seed)] = result
        print(seed, d, result["fixed_count"]["later"], flush=True)
    report["repeat"] = all(z["positive"] for z in report["seeds"].values())
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
