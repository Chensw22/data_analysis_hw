"""Check whether a directional age effect transfers to five historical vote proxies."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15.keep_vote import rv, fr, sv, late_transfer, MAIN, equal, ve

NAMES = ("older_down", "no_base_check", "older_up", "middle_down", "all_down")


def rules(age, base, new):
    older = age >= 45
    return np.stack(
        [
            older & base & ~new,
            older & ~new,
            older & ~base & new,
            (age >= 25) & (age < 45) & base & ~new,
            base & ~new,
        ]
    )


def held_rank(ids, y, cell, idx, f):
    base = np.full(len(idx), np.nan)
    seen = []
    for k in range(5):
        t, q = sv.get_rows(f"fold{k}")
        seen.append(q)
        with np.load(sv.CACHE / f"same_vote_fold{k}.npz") as z:
            for key, v in dict(t=t, q=q, ids=ids[q], labels=y[t]).items():
                equal(z[key], v)
            active = cell[q] == 4
            equal(q[active], idx[f == k])
            base[f == k] = z["raw"][:2, active].mean(0)
    assert len(np.unique(np.concatenate(seen))) == sum(map(len, seen)) == 8532
    assert np.isfinite(base).all()
    return base >= 0.5


def main():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    age = x.Age.to_numpy(float)
    cell = fr.cv.at.profiles(x, g)[0]
    data = rv.designs(ids)
    checks, test, _, actual = rv.full(data, *args, cell)
    ids_test = ids[n:]
    j = np.flatnonzero(cell[n:] == 4) + n
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], ids_test)
        ref = z["bases"][:2, j - n].mean(0)
        np.testing.assert_allclose(ref, z["ranked"][j - n], atol=1e-10, rtol=0)
        test_rules = rules(age[j], ref >= 0.5, test[0, 2])
    names, p = fr.four_choice.scored()
    equal(names, ids_test)
    equal(actual, p[j - n] >= 0.5)
    protected = (p >= 0.5) != (late_transfer.official(ids_test) >= 0.5)
    equal(protected.sum(), 34)
    real = test_rules & (actual != test[0, 2]) & ~protected[j - n]
    simulated = test_rules & (test[MAIN, 0] != test[MAIN, 2]) & ~protected[j - n]
    equal([test_rules[0].sum(), real[0].sum()], [6, 5])
    idx, held, _, f = rv.hold(data, *args, cell)
    assert len(np.unique(idx)) == len(idx) == 1637
    base = held_rank(ids, y, cell, idx, f)
    before = held[:, 0]
    after = held[0, 2]
    equal(before[MAIN].size, 1637)
    prior = json.loads((fr.cv.REPORT / "receipt_votes.json").read_text())["results"]
    net = (after == y[idx]).astype(int) - (before == y[idx])
    equal(net.sum(1), [prior[name]["combined"]["net"][0] for name in rv.NAMES])
    masks = rules(age[idx], base, after)
    delta = masks[None] * net[:, None]
    own = delta[MAIN]
    worst = delta.min(0)
    ci = ve.bootstrap(g[idx], np.vstack([own, worst]))
    results = {}
    for k, key in enumerate(NAMES):
        union = int((simulated[k] | real[k]).sum())
        overlap = int((simulated[k] & real[k]).sum())
        v = own[k]
        row = results[key] = dict(
            held_rule=int(masks[k].sum()),
            fixed=int((v > 0).sum()),
            harmed=int((v < 0).sum()),
            by_proxy=delta[:, k].sum(1).tolist(),
            by_fold=np.bincount(f, weights=v).astype(int).tolist(),
            interval=ci[k].tolist(),
            worst=int(worst[k].sum()),
            worst_interval=ci[k + len(NAMES)].tolist(),
            test_rule=int(test_rules[k].sum()),
            simulated=int(simulated[k].sum()),
            actual=int(real[k].sum()),
            overlap=overlap,
            iou=overlap / union if union else 0,
            orders=int(len(np.unique(g[j[real[k]]]))),
        )
        assert sum(row["by_fold"]) == row["fixed"] - row["harmed"] == row["by_proxy"][MAIN]
        print(key, row, flush=True)
    age_group = (cell == 4) & (age >= 45)
    a = results[NAMES[0]]
    keep = a["worst_interval"][0] > 0 and min(a["by_fold"]) >= 0 and a["iou"] >= 0.7
    report = dict(
        protocol="46484972",
        checks=checks,
        proxies=rv.NAMES,
        primary=rv.NAMES[MAIN],
        eligible=dict(
            development=int(age_group[:n].sum()),
            held=int(age_group[idx].sum()),
            test=int(age_group[n:].sum()),
        ),
        results=results,
        advance=keep,
        limits="Selected age and direction after viewing related development results. Historical scores are proxies, not the 59879182 model. Test agreement does not measure correctness. No labels assigned to the missing 161 passengers.",
    )
    (fr.cv.REPORT / "older_down.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
