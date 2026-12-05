"""Fit exact discrete integer basket likelihoods with two orderings of a logistic-mixture model."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from experiments.budget_edge_density_d05.worker import rows, ART, FEES, clf
from experiments.receipt_diffusion_d05.worker import registration
from kaggle_workflow import sha256

OUT = ART / "discrete_basket_likelihood_d05"
REPORT = ROOT / "reports" / OUT.name
K = 6


class Mixture(nn.Module):
    def __init__(self, ncols):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(ncols, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3 * K)
        )
        with torch.no_grad():
            self.layers[-1].bias[K : 2 * K] = torch.linspace(-1.8, 1.8, K)

    def forward(self, x):
        return self.layers(x).chunk(3, dim=1)


def logmass(parameters, lo, hi, first):
    w, mu, raw = parameters
    scale = 0.04 + F.softplus(raw)
    left = (lo[:, None] - mu) / scale
    right = (hi[:, None] - mu) / scale
    # Use unshifted boundary differences to avoid subtracting nearby float32 logits.
    width = (hi - lo)[:, None] / scale
    bounded = F.logsigmoid(right) + F.logsigmoid(-left) + torch.log(-torch.expm1(-width))
    components = torch.where(first[:, None], F.logsigmoid(right), bounded)
    return torch.logsumexp(F.log_softmax(w, dim=1) + components, dim=1)


def check():
    n = torch.arange(1, 1002, dtype=torch.float64)
    rng = torch.Generator().manual_seed(881)
    params = [torch.randn((1, K), generator=rng, dtype=torch.float64).expand(len(n), -1) for _ in range(3)]
    lo, hi = (torch.log(n + x) for x in (-0.5, 0.5))
    mass = logmass(params, lo, hi, n == 1).exp()
    w, loc, s = params
    cdf = (torch.softmax(w[0], dim=0) * torch.sigmoid((hi[-1] - loc[0]) / (0.04 + F.softplus(s[0])))).sum()
    diff = float(abs(cdf - mass.sum()))
    assert diff < 1e-12 and (mass > 0).all()
    return diff


def run(tag, multiplier=False, parameters=False, shuffled=False):
    proto = REPORT / ("multiplier_protocol.json" if multiplier else "protocol.json")
    x, y, g, ids, _, valid, _ = rows(allocation=True)
    del x["ReceiptTotal"]
    data = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{p}.csv", usecols=["PassengerId", *FEES])
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(data.PassengerId, ids)
    amounts = np.stack(
        [
            data[["RoomService", "Spa", "VRDeck"]].sum(axis=1, min_count=3),
            data[["FoodCourt", "ShoppingMall"]].sum(axis=1, min_count=2),
        ],
        axis=1,
    )
    dollars = np.where(valid[:, None], data[FEES].to_numpy(), 0).astype(int)
    div = np.column_stack([np.gcd.reduce(dollars[:, side], axis=1) for side in ([0, 3, 4], [1, 2])])
    denom = np.zeros_like(div)
    for j, side in enumerate(([0, 3, 4], [1, 2])):
        sub = dollars[valid][:, side]
        unit = sub // div[valid, j, None]
        np.testing.assert_array_equal(np.gcd.reduce(unit, axis=1), np.ones(len(unit), int))
        np.testing.assert_array_equal(unit * div[valid, j, None], sub)
        denom[valid, j] = unit.sum(1)
    np.testing.assert_array_equal((denom * div)[valid], amounts[valid])
    if multiplier:
        amounts = div.astype(float)
        for j, name in enumerate(("Personal", "Retail")):
            x["LogPrimitive" + name] = np.log1p(denom[:, j])
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    assert not np.intersect1d(g[t], g[q]).size
    s, ix = t[valid[t]], q[valid[q]]
    train_y = y[s].copy()
    if shuffled:
        usage = x[["Used" + c for c in FEES]].to_numpy()[s] @ (1 << np.arange(5))
        total = dollars[s].sum(1)
        blocks = pd.DataFrame(
            dict(
                home=x.HomePlanet.to_numpy()[s],
                face=usage,
                quartile=np.searchsorted(np.quantile(total, [0.25, 0.5, 0.75]), total),
            )
        )
        generator = np.random.default_rng(6589)
        for rows_ in blocks.groupby(list(blocks), sort=True).indices.values():
            train_y[rows_] = generator.permutation(y[s][rows_])
        proto = REPORT / "joint_mass_protocol.json"
    suffix = ("_multipliers" if multiplier else "") + ("_shuffled" if shuffled else "")
    dest = OUT / f"{tag}{suffix}.npz"
    if dest.exists() and not parameters:
        with np.load(dest) as z:
            np.testing.assert_array_equal(ids[ix], z["ids"])
            assert z["protocol"].item() == sha256(proto)
        return
    checkerr = check()
    features = np.column_stack(
        [registration(x, s), x[["Share" + c for c in FEES]], x[["Used" + c for c in FEES]]]
    )
    if multiplier:
        logd = np.log1p(denom)
        features = np.column_stack([features, (logd - logd[s].mean(0)) / np.maximum(0.1, logd[s].std(0))])
    data_x = features[np.r_[s, ix]]
    amount = amounts[np.r_[s, ix]]
    assert (np.isfinite(amount) & (amount >= 1) & (amount == np.round(amount))).all()
    logged = np.log(amount)
    center = logged[: len(s)].mean(0)
    sd = logged[: len(s)].std(0)
    sd = np.maximum(sd, 0.05)
    z = (logged - center) / sd
    lo = (np.log(amount - 0.5) - center) / sd
    hi = (np.log(amount + 0.5) - center) / sd
    strata = pd.DataFrame(
        dict(
            outcome=train_y,
            home=x.HomePlanet.to_numpy()[s],
            face=x[["Used" + c for c in FEES]].to_numpy()[s] @ (1 << np.arange(5)),
        )
    )
    null = z[: len(s), ::-1].copy()
    rng = np.random.default_rng(460)
    for cell in strata.groupby(list(strata), sort=True).indices.values():
        for side in range(2):
            null[cell, side] = z[rng.permutation(cell), 1 - side]

    def as_tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)

    def table(positions, labels, other):
        side = np.tile(np.arange(2), len(positions))
        return as_tensor(
            np.column_stack(
                [np.repeat(data_x[positions], 2, axis=0), np.repeat(labels, 2), side, other.ravel()]
            )
        )

    train = np.arange(len(s))
    ask = np.arange(len(s), len(s) + len(ix))
    lows, highs = as_tensor(lo[: len(s)].ravel()), as_tensor(hi[: len(s)].ravel())
    first = torch.as_tensor(amount[: len(s)].ravel() == 1)
    qlo, qhi = as_tensor(lo[len(s) :].ravel()), as_tensor(hi[len(s) :].ravel())
    qfirst = torch.as_tensor(amount[len(s) :].ravel() == 1)
    scores = []
    saved = []
    for mode, other in enumerate((np.zeros((len(s), 2)), z[: len(s), ::-1], null)):
        torch.manual_seed(1114)
        order_rng = np.random.default_rng(1114)
        inputs = table(train, train_y, other)
        model = Mixture(inputs.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.003)
        for epoch in range(42):
            if epoch == 30:
                for part in opt.param_groups:
                    part["lr"] = 0.0007
            order = order_rng.permutation(len(inputs))
            for batch in np.array_split(order, (len(order) + 255) // 256):
                i = torch.as_tensor(batch)
                loss = -logmass(model(inputs[i]), lows[i], highs[i], first[i]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        with torch.no_grad():
            qother = np.zeros((len(ask), 2)) if mode == 0 else z[ask, ::-1]
            out = []
            estimates = []
            for c in (0, 1):
                xx = table(ask, np.full(len(ask), c), qother)
                fitted = model(xx)
                if parameters:
                    estimates.append(torch.stack(fitted, dim=1).numpy().reshape(len(ix), 2, 3, K))
                out.append(logmass(fitted, qlo, qhi, qfirst).double().numpy().reshape(len(ix), 2))
            scores.append(out)
            if parameters:
                saved.append(estimates)
    if parameters and dest.exists():
        with np.load(dest) as z:
            np.testing.assert_allclose(scores, z["ll"], rtol=0, atol=1e-8)
            np.testing.assert_array_equal(z["ids"], ids[ix])
        path = OUT / f"{tag}{suffix}_parameters.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            ids=ids[ix],
            active=ix,
            params=np.asarray(saved),
            center=center,
            sd=sd,
            denom=denom[ix],
            integer=amounts[ix].astype(int),
            source=sha256(dest),
        )
        tmp.replace(path)
        print(tag, "matched parameters", flush=True)
        return
    heads = []
    for p, r in ((False, False), (True, False), (False, True), (True, True)):
        train = x.iloc[s].copy()
        query = x.iloc[ix].copy()
        for flag, j, name in ((p, 0, "PersonalSubtotal"), (r, 1, "RetailSubtotal")):
            if flag:
                train[name] = amounts[s, j]
                query[name] = amounts[ix, j]
        heads.append(clf(train, train_y).predict_proba(query)[:, 1])
    assert np.isfinite(scores).all() and (np.asarray(scores) <= 0).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        active=ix,
        ids=ids[ix],
        labels=y[s],
        used_labels=train_y,
        head=heads,
        ll=scores,
        check=checkerr,
        protocol=sha256(proto),
    )
    tmp.replace(dest)
    if parameters:
        path = OUT / f"{tag}{suffix}_parameters.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            ids=ids[ix],
            active=ix,
            params=np.asarray(saved),
            center=center,
            sd=sd,
            denom=denom[ix],
            integer=amounts[ix].astype(int),
            source=sha256(dest),
        )
        tmp.replace(path)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        for tag in (k for k in sys.argv[1:] if not k.startswith("--")):
            run(
                tag,
                multiplier="--multiplier" in sys.argv,
                parameters="--parameters" in sys.argv,
                shuffled="--shuffled" in sys.argv,
            )
