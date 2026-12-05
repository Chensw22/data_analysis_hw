"""Train a class-conditional charge denoiser and score each query using paired noise draws."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc
from torch import nn
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES
from experiments.lightpfn_d02.run import DESIGN, load_manifest

OUT = ROOT / "artifacts/receipt_diffusion_d05"


def registration(x, t):
    reg = []
    for name in sorted(CATEGORIES):
        cat = x[name].fillna("__MISSING__").astype(str).to_numpy()
        reg.append((cat[:, None] == np.unique(cat[t])).astype(float))
    for name in ("Age", "CabinNumber", "BookingSize"):
        val = x[name].to_numpy(float)
        reg.append(
            np.stack(
                [
                    np.nan_to_num((val - np.nanmean(val[t])) / max(0.1, np.nanstd(val[t]))).clip(-6, 6),
                    ~np.isfinite(val),
                ],
                axis=1,
            )
        )
    return np.column_stack(reg)


def tensors(x, t):
    costs = x[FEES].to_numpy(float)
    positive = costs > 0
    missing = ~np.isfinite(costs)
    amounts = np.zeros_like(costs)
    for j in range(costs.shape[1]):
        take = positive[:, j]
        val = np.log1p(costs[t[positive[t, j]], j])
        amounts[take, j] = (np.log1p(costs[take, j]) - val.mean()) / max(0.1, val.std())
    code = np.where(missing, 2, positive.astype(int)) @ (3 ** np.arange(5))
    return tuple(
        torch.as_tensor(a, dtype=torch.float32)
        for a in (amounts, np.c_[positive, missing], registration(x, t))
    ), code


class Denoiser(nn.Module):
    def __init__(self, nreg, npattern):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(5 + npattern + nreg + 1 + 1 + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, noisy, pat, reg, use, y, level):
        sigma = torch.sigmoid(-level).sqrt()
        phase = level / 4.0
        feat = torch.cat([noisy, pat, reg * use, use, y, phase, torch.cos(level), torch.sin(level)], dim=1)
        return sigma * noisy + self.body(feat)


def train(data, truth, t, mapped):
    x, pat, reg = data
    torch.manual_seed(2077)
    model = Denoiser(reg.shape[1], pat.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(900):
        k = torch.randint(len(t), (256,))
        idx = t[k]
        obs = pat[idx, :5]
        level = torch.rand(len(k), 1) * 9.6 - 4.8
        noise = torch.randn(len(k), 5)
        noisy = (torch.sigmoid(level).sqrt() * x[idx] + torch.sigmoid(-level).sqrt() * noise) * obs
        use = (torch.rand(len(k), 1) < 0.5).float()
        pred = model(noisy, pat[idx], reg[mapped[k]], use, truth[idx, None], level)
        loss = ((pred - noise).square() * obs).sum() / obs.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def score(model, data, q):
    x, pat, reg = data
    draws = ndtri(qmc.Sobol(5, scramble=True, seed=4301).random_base2(3))
    noise = torch.tensor(np.concatenate([draws, -draws]), dtype=torch.float32)
    sums = np.zeros((2, len(q)))
    for start in range(0, len(q), 128):
        group = q[start : start + 128]
        rows = torch.as_tensor(np.repeat(group, len(noise)))
        eps = noise.repeat(len(group), 1)
        obs = pat[rows, :5]
        for value in np.linspace(-4, 4, 6):
            level = torch.full((len(rows), 1), float(value))
            noisy = (torch.sigmoid(level).sqrt() * x[rows] + torch.sigmoid(-level).sqrt() * eps) * obs
            for has in (0, 1):
                losses = []
                for label in (-1, 1):
                    pred = model(
                        noisy,
                        pat[rows],
                        reg[rows],
                        torch.full_like(level, has),
                        torch.full_like(level, label),
                        level,
                    )
                    losses.append(
                        ((pred - eps).square() * obs).sum(1).reshape(len(group), -1).mean(1).double().numpy()
                    )
                sums[has, start : start + len(group)] += 0.8 * (losses[0] - losses[1])
    return sums


def run(tags, sleep_baseline=False):
    x, y, g, ids = load_manifest()
    with (
        np.load(DESIGN / "design.npz") as z,
        np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as v,
    ):
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(v["ids"], ids)
        f, r, known = z["folds"][0, : len(y)], z["reserved"][: len(y)], v["known"]
    truth = torch.as_tensor(2 * y.astype(int) - 1, dtype=torch.float32)
    folder = ROOT / "artifacts/joint_receipt_diffusion_d05" if sleep_baseline else OUT
    folder.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        active = x[FEES].gt(0).any(axis=1).to_numpy()
        t = t[active[t]]
        file = folder / f"{tag}.npz"
        if file.exists():
            with np.load(file) as z:
                for key, v in (("t", t), ("labels", y[t]), ("q", q), ("ids", ids[q]), ("active", active[q])):
                    np.testing.assert_array_equal(z[key], v)
            continue
        data, code = tensors(x, t)
        rng = np.random.default_rng(605)
        perm = t.copy()
        strata = code[t] * 2 + y[t].astype(int)
        if sleep_baseline:
            sleep = x.CryoSleep.fillna("__MISSING__").astype(str).to_numpy()
            levels = np.unique(sleep[t])
            fields = torch.tensor(sleep[:, None] == levels, dtype=torch.float32)
            data = (data[0], torch.cat([data[1], fields], dim=1), data[2])
            strata = strata * len(levels) + np.searchsorted(levels, sleep[t])
        for key in np.unique(strata):
            j = np.flatnonzero(strata == key)
            perm[j] = t[rng.permutation(j)]
        np.testing.assert_array_equal(code[perm], code[t])
        np.testing.assert_array_equal(y[perm], y[t])
        result = np.zeros((2, 2, len(q)))
        for i, mapped in enumerate((t, perm)):
            net = train(data, truth, torch.as_tensor(t), torch.as_tensor(mapped))
            result[i][:, active[q]] = score(net, data, q[active[q]])
        assert np.isfinite(result).all()
        temp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            t=t,
            labels=y[t],
            q=q,
            ids=ids[q],
            active=active[q],
            density=result,
            permuted=ids[perm],
            states=code[t],
        )
        temp.replace(file)
        print(tag, len(t), active[q].sum(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run([s for s in sys.argv[1:] if s != "--sleep"], sleep_baseline="--sleep" in sys.argv)
