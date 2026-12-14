"""Can other bookings with double or half the charge identify an unobserved price level?"""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import low_bill_prior as low
from experiments.local_d14 import aligned_prices as ap

rr = low.rr
GAPS = dict(
    twice=1000 * np.log(2), lower=1000 * np.log(2) - 10, higher=1000 * np.log(2) + 10, triple=1000 * np.log(3)
)


def multiples(h, g, z, sd, gap):
    rate = (0.1, 0.05)[h]
    peak = ap.PEAK[h]
    density = np.full((2, len(g)), 0.25)
    for sign in (-1, 1):
        for diff in (-1, 0, 1):
            shift = sign * gap + diff * peak
            i, j, k = ap.neighbors(g, z, sd, shift)
            assert not (g[i] == g[j]).any()
            scale = np.sqrt(sd[i] ** 2 + sd[j] ** 2 + 0.15**2)
            mass = np.bincount(i, weights=k / (np.sqrt(2 * np.pi) * scale), minlength=len(g))
            for target in (0, 1):
                donor = target + diff
                if donor in (0, 1):
                    density[target] += mass * (rate if donor else 1 - rate)
    return np.log(density[1] / density[0])


def aligned(frame, idx, h, L):
    x = frame.iloc[idx]
    age = np.digitize(x.Age, [18, 25])
    route = x.Destination.map({"55 Cancri e": 0, "PSO J318.5-22": 1, "TRAPPIST-1e": 2}).to_numpy(int)
    z = L - ap.AGE[h, age] - ap.ROUTE[h, route]
    assert np.isfinite(z).all()
    return z


def run():
    frame = pd.concat(
        [
            pd.read_csv(rr.ROOT / f"data/official/{tag}.csv", usecols=["PassengerId", "Age", "Destination"])
            for tag in ("train", "test")
        ],
        ignore_index=True,
    )
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    stats = {}
    for h, idx, g, fold, L, sd, u, r, y in rr.visible():
        np.testing.assert_array_equal(groups[idx], g)
        z = aligned(frame, idx, h, L)
        fields = {key: multiples(h, g, z, sd, d) for key, d in GAPS.items()}
        by_home = {}
        for key, f in (("orders", fold), ("blocks", (g // 128) % 5)):
            results = {}
            for name, field in fields.items():
                record = low.masked(g, f, L, y, u, r, field)
                a, b = record["correct"][:2]
                results[name] = dict(
                    before=a,
                    after=b,
                    net=b - a,
                    log_gain=record["log_gain"][1],
                    brier_reduction=record["brier_reduction"][1],
                    slopes=record["beta"],
                )
                print(h, key, name, b - a, record["log_gain"][1], flush=True)
            assert len({item["before"] for item in results.values()}) == 1
            by_home[key] = results
        stats[ap.HOME[h]] = dict(n=len(idx), **by_home)
    totals = {}
    for split in ("orders", "blocks"):
        totals[split] = {
            key: {
                m: round(sum(home[split][key][m] for home in stats.values()), 6)
                for m in ("before", "after", "net", "log_gain", "brier_reduction")
            }
            for key in GAPS
        }
    ok = all(
        row["twice"]["net"] > 0
        and row["twice"]["log_gain"] > max(0, row["lower"]["log_gain"], row["higher"]["log_gain"])
        for row in totals.values()
    )
    report = dict(
        protocol="c3fc6420",
        log_gaps=GAPS,
        by_home=stats,
        totals=totals,
        advance=ok,
        limits="The log-price peaks were noticed on the visible roster. Only held deck fields are scored. All price-matching donors come from other orders. No transported labels.",
    )
    print(totals, ok, flush=True)
    (rr.REPORT / "price_multiples.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
