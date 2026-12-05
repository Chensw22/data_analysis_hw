"""Enumerate the reverse diffusion process for every five-service use pattern."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from experiments.catboost_single_missing_d03.run import FEES
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from experiments.receipt_diffusion_d05.worker import registration
from experiments.receipt_heterogeneity_d05.worker import MATCH, STATES

OUT = ROOT / "artifacts/discrete_receipt_diffusion_d05"
RATES = np.array([0.0, 0.06, 0.15, 0.28, 0.40, 0.50])


def kernels():
    h = np.sum(STATES[:, None] != STATES[None, :], axis=2)

    def matrix(rate):
        return rate**h * (1 - rate) ** (5 - h)

    saved = []
    for before, after in zip(RATES[:-1], RATES[1:]):
        step = (after - before) / (1 - 2 * before)
        a, b, c = matrix(before), matrix(step), matrix(after)
        np.testing.assert_allclose(a @ b, c, atol=1e-13)
        # Index order: current state j, hypothesized clean state i, preceding state k.
        ker = (a[None, :, :] * b.T[:, None, :]) / c.T[:, :, None]
        np.testing.assert_allclose(ker.sum(2), 1, atol=1e-13)
        saved.append(torch.tensor(ker, dtype=torch.float32))
    return saved


def model_fit(reg, sleep, y, clean, t, mapped):
    torch.manual_seed(732)
    model = nn.Sequential(
        nn.Linear(reg.shape[1] + sleep.shape[1] + 5 + 3, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 32),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    rates = torch.tensor(RATES[1:], dtype=torch.float32)
    states = torch.tensor(STATES, dtype=torch.bool)
    for _ in range(900):
        choices = torch.randint(len(t), (256,))
        ix = t[choices]
        lev = torch.randint(5, (len(ix),))
        rate = rates[lev, None]
        noisy = states[clean[ix]] ^ (torch.rand(len(ix), 5) < rate)
        keep = (torch.rand(len(ix), 1) < 0.5).float()
        x = torch.cat(
            [noisy.float() * 2 - 1, reg[mapped[choices]] * keep, sleep[ix], keep, y[ix, None], rate * 2],
            dim=1,
        )
        loss = nn.functional.cross_entropy(model(x), clean[ix])
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model.eval()


@torch.inference_mode()
def distributions(model, reg, sleep, q, kernels):
    bits = torch.tensor(STATES * 2 - 1, dtype=torch.float32)
    result = np.empty((2, 2, len(q), 32))
    for start in range(0, len(q), 64):
        rows = q[start : start + 64]
        n = len(rows)
        noisy = bits.repeat(n, 1)
        row = np.repeat(rows, 32)
        for keep in (0, 1):
            for outcome in (0, 1):
                mass = torch.full((n, 32), 1 / 32)
                fixed = torch.cat(
                    [
                        noisy,
                        reg[row] * keep,
                        sleep[row],
                        torch.full((n * 32, 1), float(keep)),
                        torch.full((n * 32, 1), float(2 * outcome - 1)),
                    ],
                    dim=1,
                )
                for k in reversed(range(5)):
                    x = torch.cat([fixed, torch.full((n * 32, 1), float(RATES[k + 1] * 2))], dim=1)
                    clean = model(x).softmax(1).reshape(n, 32, 32)
                    weighted = mass[:, :, None] * clean
                    # Each of the 32 current states uses its own clean-to-preceding transition.
                    mass = torch.bmm(weighted.permute(1, 0, 2), kernels[k]).sum(0)
                    torch.testing.assert_close(mass.sum(1), torch.ones(n), atol=2e-6, rtol=1e-6)
                result[keep, outcome, start : start + n] = mass.numpy()
    return result


def run(tags):
    x, y, group, ids = load_manifest()
    charge = x[FEES].to_numpy()
    comp = np.isfinite(charge).all(1)
    clean = torch.tensor((charge > 0).astype(int) @ (2 ** np.arange(5)), dtype=torch.long)
    partial = np.where(np.isfinite(charge), (charge > 0).astype(int), 2) @ (3 ** np.arange(5))
    outcome = torch.tensor(2 * y.astype(int) - 1, dtype=torch.float32)
    state = x.CryoSleep.fillna("__MISSING__").astype(str).to_numpy()
    with (
        np.load(DESIGN / "design.npz") as d,
        np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as v,
    ):
        np.testing.assert_array_equal(d["ids"], ids)
        np.testing.assert_array_equal(v["ids"], ids)
        f, r, held = d["folds"][0, : len(y)], d["reserved"][: len(y)], v["known"]
    kernel = kernels()
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(held & (f == k))
        assert not np.intersect1d(group[t], group[q]).size
        t = t[comp[t]]
        dest = OUT / f"{tag}.npz"
        if dest.exists():
            with np.load(dest) as z:
                for key, val in (
                    ("t", t),
                    ("labels", y[t]),
                    ("q", q),
                    ("ids", ids[q]),
                    ("pattern", partial[q]),
                ):
                    np.testing.assert_array_equal(z[key], val)
            continue
        reg = torch.tensor(registration(x, t), dtype=torch.float32)
        sleep = torch.tensor((state[:, None] == np.unique(state[t])).astype(float), dtype=torch.float32)
        perm = t.copy()
        rng = np.random.default_rng(873)
        for label in (0, 1):
            for sl in np.unique(state[t]):
                ix = np.flatnonzero((y[t] == label) & (state[t] == sl))
                perm[ix] = t[rng.permutation(ix)]
        likelihoods = []
        for mapped in (t, perm):
            net = model_fit(reg, sleep, outcome, clean, torch.as_tensor(t), torch.as_tensor(mapped))
            p = distributions(net, reg, sleep, q, kernel)
            np.testing.assert_allclose(p.sum(3), 1, atol=2e-6)
            observed = np.einsum("ahns,ns->ahn", p, MATCH[partial[q]])
            assert (observed > 0).all() and (observed <= 1 + 2e-6).all()
            likelihoods.append(np.log(observed[:, 1]) - np.log(observed[:, 0]))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, t=t, labels=y[t], q=q, ids=ids[q], pattern=partial[q], permuted=ids[perm], ll=likelihoods
        )
        tmp.replace(dest)
        print(tag, len(t), len(q), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(sys.argv[1:])
