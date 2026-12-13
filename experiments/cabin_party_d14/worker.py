"""Model the observed unbilled Earth/G subset of each booking as one unit."""

import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.earth_d14.worker import ART, ROOT, SOURCE, FEES, WEIGHT, TAGS, load_manifest, sha256, split

OUT = ART / "cabin_party_d14"
SEED = 441
SUBSAMPLES = [f"reduced{k}" for k in range(4)]


def eligible(x):
    return (
        (x.HomePlanet.eq("Earth") & x.Deck.eq("G") & ~x[FEES].gt(0).any(axis=1)).fillna(False).to_numpy(bool)
    )


def design(x, g, active):
    # Booking-level fields use only roster attributes. Unbilled members of
    # one booking can have different ages, sleep status and destinations.
    r = np.flatnonzero(active)
    asleep = x.CryoSleep.map({"True": 1.0, "False": 0.0}).fillna(0.5)
    other = x[FEES].fillna(0)
    money = other.sum(axis=1)
    retail = other.FoodCourt + other.ShoppingMall
    grouped = (
        pd.DataFrame(
            dict(
                youngest=x.Age,
                oldest=x.Age,
                payers=(money > 0).astype(int),
                shop=np.log1p(retail),
                personal=np.log1p(money - retail),
            )
        )
        .groupby(g)
        .agg(dict(youngest="min", oldest="max", payers="sum", shop="max", personal="max"))
    )
    sub = (
        pd.DataFrame(
            dict(
                count=np.ones(len(r), int),
                side=x.Side.iloc[r].eq("S").astype(int),
                cabin=x.CabinNumber.iloc[r],
                asleep=asleep.iloc[r],
                age=x.Age.iloc[r],
                children=x.Age.iloc[r].lt(13).astype(int),
                route=x.Destination.iloc[r].eq("TRAPPIST-1e").astype(float),
                size=x.BookingSize.iloc[r],
            )
        )
        .groupby(g[r])
        .agg(
            dict(
                count="sum",
                side="mean",
                cabin="median",
                asleep="mean",
                age="mean",
                children="sum",
                route="mean",
                size="first",
            )
        )
    )
    summary = sub.join(grouped)
    signed = (2 * summary.side - 1) * (summary.cabin + 1)
    summary.insert(3, "signed", signed)
    single = summary.reindex(g).reset_index(drop=True)
    single["individual_age"] = x.Age
    single["individual_asleep"] = asleep
    single["individual_destination"] = x.Destination
    return summary, single


def indices(tag, g, active, n):
    if tag in SUBSAMPLES:
        t, _ = split("fresh" + tag[-1])
        _, q = split("full")
    else:
        t, q = split(tag)
    assert t.max() < n and not np.intersect1d(g[t], g[q]).size
    t, q = t[active[t]], q[active[q]]
    np.testing.assert_array_equal(np.sort(t), np.flatnonzero(active & np.isin(g, g[t])))
    # The old five-fold reference masks some members of held-out bookings.
    # Predict complete orders for allocation. Score only the original rows.
    q = np.flatnonzero(active & np.isin(g, g[q]))
    return t, q


def predict(tag, seed):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo import CausiloClassifier

    torch.set_num_threads(3)
    start = time.monotonic()
    x, y, g, ids = load_manifest()
    active = eligible(x)
    summary, single = design(x, g, active)
    t, q = indices(tag, g, active, len(y))

    def forecast(X, target, Q):
        model = CausiloClassifier(
            checkpoint_path=SOURCE / "model.safetensors",
            device="cpu",
            random_state=seed,
            n_estimators=1,
            max_context=2048,
            use_kv_cache=True,
        )
        assert len(X) <= 2048
        model.fit(X, target)
        np.testing.assert_array_equal(model.classes_, np.arange(len(np.unique(target))))
        p = np.concatenate([model.predict_proba(Q.iloc[i : i + 64]) for i in range(0, len(Q), 64)]).astype(
            float
        )
        np.testing.assert_allclose(p.sum(1), 1.0, atol=2e-6)
        return p

    # No target is looked up outside t. Fit one row per booking, then
    # compare with an ordinary one-row-per-person fit using the same summary.
    tid, idx, size = np.unique(g[t], return_inverse=True, return_counts=True)
    qid, inverse = np.unique(g[q], return_inverse=True)
    positives = np.bincount(idx, weights=y[t])
    states = np.where(positives == 0, 0, np.where(positives == size, 2, 1))
    joint = forecast(summary.loc[tid], states, summary.loc[qid])[inverse]
    person = forecast(single.iloc[t], y[t], single.iloc[q])[:, 1]
    elapsed = time.monotonic() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    path = OUT / f"{tag}_{seed}.npz"
    np.savez_compressed(
        path,
        ids=ids[q],
        q=q,
        support=t,
        labels=y[t],
        seed=seed,
        weights=WEIGHT,
        person=person,
        joint=joint,
        elapsed=elapsed,
        peak_mib=rss,
    )
    print(tag, seed, len(tid), len(qid), round(elapsed, 1), "s", round(rss), "MiB", flush=True)


def run(seed=SEED, tags=TAGS + SUBSAMPLES):
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    OUT.mkdir(exist_ok=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in tags:
        if not (OUT / f"{tag}_{seed}.npz").exists():
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.cabin_party_d14.worker",
                    tag,
                    str(seed),
                ],
                cwd=ROOT,
                check=True,
                env=env,
            )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) == 3:
            predict(sys.argv[1], int(sys.argv[2]))
        else:
            run()
