"""Exactly integrate all 220 anchor triples in each of two disjoint matched neighborhoods."""

from itertools import combinations, permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from experiments.booking_subset_energy_d05.design import inputs
from experiments.booking_bill_permanent_d05.worker import fit as exact_fit, person_y, tensors
from experiments.solo_bill_matching_d05.worker import OUT, REPORT, groups_for_training, independent_fit, query
from kaggle_workflow import sha256
from scored_context_incumbent import ART

TRIPLES = np.asarray(list(combinations(range(12), 3)))
PERMS = np.asarray(list(permutations(range(4))))


def near_banks(s, q, home, total):
    ans = []
    for row in q:
        pop = s[home[s] == home[row]]
        ix = pop[np.argsort(abs(total[pop] - total[row]), kind="stable")[:24]]
        assert len(ix) == 24 and len(np.unique(ix)) == 24
        ans.append(ix.reshape(12, 2).T)
    return np.stack(ans)


def integrate(parts, rows, banks, y, w, exact):
    # Process a few queries at once to keep peak memory independent of total roster size.
    all_scores = []
    actual = []
    for start in range(0, len(rows), 6):
        r = rows[start : start + 6]
        a = banks[start : start + 6, :, TRIPLES]
        m = np.concatenate([np.broadcast_to(r[:, None, None, None], (*a.shape[:3], 1)), a], axis=3).reshape(
            -1, 4
        )
        _, reg, bill = tensors(parts, {4: m})[4]
        ls = np.zeros(m.shape, int)
        ls[:, 1:] = y[m[:, 1:]]
        outcomes = []
        focal = []
        for c in (0, 1):
            ls[:, 0] = c
            mat = (person_y(reg, ls) @ w) @ bill.transpose(0, 2, 1)
            if exact:
                perm = mat[:, np.arange(4), PERMS].sum(-1)
                norm = logsumexp(perm, axis=1)
                identity = mat.trace(axis1=1, axis2=2) - norm
                single = logsumexp(perm[:, PERMS[:, 0] == 0], axis=1) - norm
            else:
                logrow = mat.diagonal(axis1=1, axis2=2) - logsumexp(mat, axis=2)
                identity = logrow.sum(1)
                single = logrow[:, 0]
            outcomes.append(identity.reshape(len(r), 2, len(TRIPLES)))
            focal.append(single.reshape(len(r), 2, len(TRIPLES)).mean((1, 2)))
        u, v = outcomes
        arithmetic = (v - u).mean(2)
        mixture = logsumexp(v, axis=2) - logsumexp(u, axis=2)
        all_scores.append(np.stack([arithmetic, mixture]).transpose(2, 0, 1))
        actual.append(np.stack(focal))
    return np.concatenate(all_scores, axis=-1), np.concatenate(actual, axis=-1)


def run(tag, ids, y, parts):
    source = OUT / f"{tag}.npz"
    path = OUT / f"{tag}_integrated.npz"
    proto = sha256(REPORT / "integrated_protocol.json")
    if path.exists():
        with np.load(path) as z:
            assert z["source"].item() == sha256(source) and z["protocol"].item() == proto
        return
    with np.load(source) as z:
        s, ix, t, q, prior, anchors, evidence = (
            z[k] for k in ("s", "active", "t", "q", "prior", "donors", "evidence")
        )
        original = z["train_sets"]
    home = parts[1][:, 0]
    total = np.log1p(parts[-1].sum(1))
    groups, cells = groups_for_training(s, home, total, np.random.default_rng(358))
    np.testing.assert_array_equal(groups, original)
    banks = near_banks(s, ix, home, total)
    tab = tensors(parts, {4: groups})
    fake = y.copy()
    rng = np.random.default_rng(774)
    for cell in cells:
        fake[cell] = rng.permutation(y[cell])
    e = []
    obs = []
    for j, target in enumerate((y, fake)):
        models = []
        proper = []
        for i, exact in enumerate((False, True)):
            w = exact_fit(tab, target, False) if exact else independent_fit(tab, target)
            original, _ = query(parts, ix, anchors, y, w, exact)
            np.testing.assert_allclose(original, evidence[j, i], atol=1e-9)
            v, lp = integrate(parts, ix, banks, y, w, exact)
            models.append(v)
            proper.append(lp)
        e.append(models)
        obs.append(proper)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        labels=y[s],
        ids=ids[ix],
        active=ix,
        banks=banks,
        donor_labels=y[banks],
        prior=prior,
        evidence=e,
        logp=obs,
        source=sha256(source),
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, ids, y, parts)
