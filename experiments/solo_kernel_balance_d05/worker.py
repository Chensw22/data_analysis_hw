"""Cross-fit entropy-balancing weights against single-passenger feature means."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits
from experiments.solo_domain_transport_d05.worker import (
    ART,
    OUT as DOMAIN,
    fit,
    CATEGORIES,
    load_manifest,
    sha256,
)

OUT = ART / "solo_kernel_balance_d05"
PROTO = ROOT / "reports" / OUT.name / "protocol.json"


def encode(x, fitrows):
    blocks = []
    for col in x:
        if col in CATEGORIES:
            a = x[col].to_numpy()
            keys = np.unique(a[fitrows])
            blocks.append((a[:, None] == keys).astype(float))
        else:
            a = x[col].to_numpy(float)
            vals = np.sort(a[fitrows][np.isfinite(a[fitrows])])
            p = (np.searchsorted(vals, a, side="left") + np.searchsorted(vals, a, side="right")) / (
                2 * len(vals)
            )
            blocks.append(np.column_stack((np.where(np.isfinite(a), 2 * p - 1, 0), ~np.isfinite(a))))
    return np.column_stack(blocks)


def featuremap(v, tr, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.choice(tr, (2, 2048))
    bandwidth = np.median(np.linalg.norm(v[a] - v[b], axis=1))
    assert bandwidth > 0
    proj = rng.normal(size=(v.shape[1], 64)) / bandwidth
    waves = np.sqrt(2 / 64) * np.cos(v @ proj + rng.uniform(0, 2 * np.pi, 64))
    return np.column_stack([v / np.sqrt(14), waves])


def balance(phi, source, target, prior, hold):
    base = np.log(prior[source])
    v = phi[source]
    mean = phi[target].mean(axis=0)
    ridge = 0.001

    def objective(beta):
        scores = base + v @ beta
        loss = logsumexp(scores) - mean @ beta + ridge * (beta @ beta) / 2
        return loss, v.T @ softmax(scores) - mean + ridge * beta

    opt = minimize(
        objective, np.zeros(v.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-10, "maxiter": 250}
    )
    assert opt.success, opt.message
    norm = logsumexp(base + v @ opt.x) - logsumexp(base)
    return np.exp(np.clip(phi[hold] @ opt.x - norm, np.log(0.125), np.log(8.0)))


def run(tag):
    x, y, g, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    source = DOMAIN / f"{tag}.npz"
    with np.load(source) as z:
        t, q, ix, inner = z["t"], z["q"], z["active"], z["inner"]
        np.testing.assert_array_equal(z["ids"], ids[ix])
        np.testing.assert_array_equal(z["labels"], y[t])
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(source)
            assert z["protocol"].item() == sha256(PROTO)
        return
    groups = g[t]
    solo = size[t] == 1
    prior = 1 / size[t]
    labels = y[t]
    fake = labels.copy()
    rng = np.random.default_rng(1947)
    cells = pd.DataFrame(
        dict(fold=inner, domain=solo, home=x.HomePlanet.to_numpy()[t], sleep=x.CryoSleep.to_numpy()[t])
    )
    for rows in cells.groupby(list(cells), sort=True).indices.values():
        fake[rows] = rng.permutation(labels[rows])
    ratios = np.ones((2, 3, len(t)))
    covered = np.zeros(len(t), bool)
    for fold in range(3):
        tr, hold = np.flatnonzero(inner != fold), np.flatnonzero((inner == fold) & ~solo)
        assert not np.intersect1d(groups[tr], groups[hold]).size
        covered[hold] = True
        features = encode(x.iloc[t], tr)
        for j, seed in enumerate((492, 1601)):
            phi = featuremap(features, tr, seed)
            ratios[j, 0, hold] = balance(phi, tr[~solo[tr]], tr[solo[tr]], prior, hold)
            for arm, bins in enumerate((labels, fake), start=1):
                for c in (0, 1):
                    src = tr[~solo[tr] & (bins[tr] == c)]
                    target = tr[solo[tr] & (bins[tr] == c)]
                    ask = hold[bins[hold] == c]
                    ratios[j, arm, ask] = balance(phi, src, target, prior, ask)
    np.testing.assert_array_equal(covered, ~solo)
    w = ratios * prior
    for c in (0, 1):
        src = (~solo) & (labels == c)
        n = int((solo & (labels == c)).sum())
        w[:, :, src] *= n / w[:, :, src].sum(2)[:, :, None]
    scores = np.empty((2, 3, len(ix)))
    for j, bank in enumerate(w):
        for arm, weights in enumerate(bank):
            scores[j, arm] = fit(x.iloc[t], labels, weights, 450).predict_proba(x.iloc[ix])[:, 1]
    # An independent random kernel measures held balance, including dimensions outside either fitted map.
    sample = np.r_[t, ix]
    train = np.arange(len(t))
    eval_phi = featuremap(encode(x.iloc[sample], train), train, 9617)
    diags = np.empty((2, 3, 2))
    for c in (0, 1):
        src = np.flatnonzero((~solo) & (labels == c))
        if tag == "full":
            diags[:, :, c] = np.nan
            continue
        mean = eval_phi[len(t) :][y[ix] == c].mean(0)
        for j, bank in enumerate(w):
            for arm, wt in enumerate(bank):
                diags[j, arm, c] = np.linalg.norm(np.average(eval_phi[src], weights=wt[src], axis=0) - mean)
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=labels,
        weights=w,
        scores=scores,
        outer_balance=diags,
        source=sha256(source),
        protocol=sha256(PROTO),
    )
    temp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag)
