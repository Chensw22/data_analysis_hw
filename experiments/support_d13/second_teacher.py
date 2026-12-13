"""Test a smooth random-Fourier logistic teacher on disjoint booking folds.
Preserve each neighbor view and held-readout split of 59789584. A second arm
exposes only differences between the teachers' estimated probabilities.
"""

from pathlib import Path
import sys, json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.support_d13.run import (
    raw,
    fit,
    teacher,
    load,
    get_rows,
    FEES,
    production,
    OUT,
)
from online_iteration_d11 import replay, odds
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from threadpoolctl import threadpool_limits


def encoder(data):
    X = data["raw"]
    feats = [X - X.mean(0)]
    for seed, (view, gamma, count) in enumerate(
        [
            ("raw", 0.065, 160),
            ("spatial", 0.27, 96),
            ("receipt", 0.24, 112),
            ("demographic", 0.6, 64),
        ]
    ):
        r = RBFSampler(gamma=gamma, n_components=count, random_state=674 + seed)
        feats.append(r.fit_transform(data[view]) * 2.5)
    return np.ascontiguousarray(np.column_stack(feats))


def smooth(t, q, ids, y, x):
    groups = ids[t].astype("U4")
    p = np.full(len(t), np.nan)
    preds = []
    for a, b in GroupKFold(3, shuffle=True, random_state=47).split(t, groups=groups):
        assert not np.intersect1d(groups[a], groups[b]).size
        model = LogisticRegression(C=1.2, max_iter=300, tol=0.0001).fit(
            x[t[a]], y[t[a]]
        )
        p[b] = model.predict_proba(x[t[b]])[:, 1]
        preds.append(model.predict_proba(x[q])[:, 1])
    assert np.isfinite(p).all()
    return np.r_[p, np.mean(preds, axis=0)]


def views(tag, t, q, data, values):
    if tag.startswith("alt"):
        with np.load(
            ROOT
            / "artifacts"
            / "independent_booking_partition_d05"
            / f"fold{tag[3:]}.npz"
        ) as z:
            emb = z["coordinates"]
    else:
        with np.load(
            ROOT
            / "artifacts"
            / "tabicl_hierarchical_regions_d04"
            / f"{tag}_geometry.npz"
        ) as z:
            emb = z["coords"]
    eta = odds(np.clip(values, 0.01, 0.99))
    emb = emb / np.linalg.norm(emb[: len(t)].std(0))
    r = data["raw"][np.r_[t, q]]
    r = r / np.linalg.norm(r[: len(t)].std(0))
    for name in ("spatial", "demographic"):
        yield name, data[name][np.r_[t, q]]
    yield "tab", emb
    yield "joint", np.c_[emb, r]
    yield "risk", np.c_[emb, r, eta * 0.65]


def neighbors(t, v):
    nei = []
    for chunk in np.array_split(v[len(t) :], max(1, (len(v) - len(t)) // 180)):
        d = cdist(chunk, v[: len(t)], "sqeuclidean")
        ix = np.argpartition(d, 80, axis=1)[:, :80]
        ix = np.take_along_axis(
            ix, np.take_along_axis(d, ix, axis=1).argsort(1), axis=1
        )
        nei.append(ix)
    return np.concatenate(nei)


def summaries(t, index, y, values):
    prior = values[: len(t)][index]
    query = values[len(t) :, None]
    residual = y[t][index] - prior
    match = residual * (0.2 - np.abs(prior - query)) * 4
    vec = []
    for a, b in [(0, 8), (8, 32), (32, 80)]:
        for f in (residual, match, prior - query):
            vec.append(f[:, a:b].sum(1) / np.sqrt(b - a))
    return np.column_stack(vec)


def features(tag, ids, y, data, x):
    t, q = get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    tree = teacher(tag, ids, t, q)[0]
    alt = smooth(t, q, ids, y, x)
    res = []
    for (name, v), (_, v0) in zip(
        views(tag, t, q, data, alt), views(tag, t, q, data, tree)
    ):
        index = neighbors(t, v)
        index0 = neighbors(t, v0) if name == "risk" else index
        original = summaries(t, index0, y, tree)
        repl = summaries(t, index, y, alt)
        res.append(np.stack((original, repl, repl - original)))
    return q, np.concatenate(res, axis=2), alt[len(t) :]


def table(y, base, delta, mask):
    pred = odds(base[mask])
    updated = pred + delta[mask]
    old = (pred >= 0) == y[mask]
    new = (updated >= 0) == y[mask]
    return dict(
        fixed=int((~old & new).sum()),
        harmed=int((old & ~new).sum()),
        net=int(new.sum() - old.sum()),
    )


def main():
    ids, y, p, known, _ = load()
    a = load(True)[2]
    _, _, best, mb, _ = production()
    n = len(y)
    df = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{k}.csv") for k in ("train", "test")],
        ignore_index=True,
    )
    data = raw(ids)
    x = encoder(data)
    zero = df[FEES].sum(axis=1).to_numpy() == 0
    earth = df.HomePlanet.eq("Earth").to_numpy()
    tags = [f"{prefix}{k}" for prefix in ("fold", "alt") for k in range(5)] + ["full"]
    sessions = {}
    for tag in tags:
        sessions[tag] = features(tag, ids, y, data, x)
        print("fitted", tag, flush=True)
    with np.load(
        ROOT / "artifacts/proposal_d13_neighborhood/prediction_packet.npz"
    ) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        champion = replay(z)
    baselines = {"fold": p[:n], "alt": a[:n], "matched": best[:n], "test": best[n:]}
    start = {k: np.zeros(len(v)) for k, v in baselines.items()}
    heads = {}
    for name, gate, cols, w, ridge in [
        ("zero", zero, slice(0, 18), 0, 24),
        ("earth", earth, slice(18, None), 2, 80),
    ]:
        with np.load(OUT / (name + ".npz")) as z:
            ref = {
                "fold": odds(z["held"]) - odds(p[:n]),
                "alt": odds(z["alternate"]) - odds(a[:n]),
                "test": z["x"] @ z["beta"] * z["gate"],
            }
            ref["matched"] = ref["fold"]
            np.testing.assert_allclose(
                sessions["full"][1][0, :, cols], z["x"], atol=1e-12
            )
        for key in start:
            start[key] += ref[key]
        heads[name] = {"original": ref}
        for kind in ("replace", "paired", "contrast"):

            def design(z):
                z = z[:, :, cols]
                return {"replace": z[1], "paired": np.c_[z[0], z[1]], "contrast": z[2]}[
                    kind
                ]

            result = {}
            for prefix, base in [("fold", p), ("alt", a)]:
                d = np.full(n, np.nan)
                for k in range(5):
                    q, f, _ = sessions[f"{prefix}{k}"]
                    f = design(f)
                    g = ids[q].astype("U4").astype(int)
                    for j in range(4):
                        test = g % 4 == j
                        tr = ~test
                        assert not np.intersect1d(g[tr], g[test]).size
                        beta = fit(
                            f[tr], base[q[tr]], y[q[tr]], ridge * len(q) / 1800, w
                        )
                        d[q[test]] = f[test] @ beta * gate[q[test]]
                result[prefix] = d
            result["matched"] = result["fold"]
            q = np.concatenate([sessions[f"fold{k}"][0] for k in range(5)])
            f = np.concatenate([design(sessions[f"fold{k}"][1]) for k in range(5)])
            beta = fit(f, p[q], y[q], ridge * len(q) / 1350, w)
            idx, v, _ = sessions["full"]
            np.testing.assert_array_equal(idx, np.arange(n, len(ids)))
            result["test"] = design(v) @ beta * gate[idx]
            heads[name][kind] = result
    np.testing.assert_allclose(
        expit(odds(best[n:]) + start["test"]), champion, atol=1e-12
    )
    metrics = {}
    packs = dict(ids=ids[n:], parent=champion, teacher=sessions["full"][2])
    for kind in ("replace", "paired", "contrast"):
        for which in ("zero", "earth", "both"):
            name = kind + "_" + which
            metrics[name] = {}
            for key, current in start.items():
                d = np.zeros_like(current)
                for arm in ("zero", "earth"):
                    if which not in ("both", arm):
                        continue
                    d += heads[arm][kind][key]
                    if kind != "contrast":
                        d -= heads[arm]["original"][key]
                if key == "test":
                    metrics[name][key] = int(
                        ((champion >= 0.5) != (odds(champion) + d >= 0)).sum()
                    )
                else:
                    mask = {"fold": known, "alt": np.ones_like(known), "matched": mb}[
                        key
                    ]
                    metrics[name][key] = table(
                        y, expit(odds(baselines[key]) + current), d, mask
                    )
                if key != "matched":
                    packs[name + "_" + key] = d
            print(name, metrics[name], flush=True)
    np.savez_compressed(OUT / "second_teacher.npz", **packs)
    (OUT / "second_teacher.json").write_text(json.dumps(metrics, indent=2) + "\n")


def combine():
    """Use independent teacher agreement as a reliability signal for a correction."""
    ids, y, p, known, _ = load()
    a = load(True)[2]
    _, _, best, mb, _ = production()
    n = len(y)
    baselines = {"fold": p[:n], "alt": a[:n], "matched": best[:n], "test": best[n:]}
    start = {k: np.zeros(len(v)) for k, v in baselines.items()}
    heads = {}
    for name in ["zero", "earth"]:
        with np.load(OUT / (name + ".npz")) as z:
            ref = {
                "fold": odds(z["held"]) - odds(p[:n]),
                "alt": odds(z["alternate"]) - odds(a[:n]),
                "test": z["x"] @ z["beta"] * z["gate"],
            }
            ref["matched"] = ref["fold"]
        heads[name] = ref
        for key in start:
            start[key] += ref[key]
    with np.load(OUT / "second_teacher.npz") as z:
        teacher = {k: z[k] for k in z}
    np.testing.assert_allclose(
        expit(odds(best[n:]) + start["test"]), teacher["parent"], atol=1e-12
    )

    def shared(u, v):
        return np.where(u * v > 0, np.sign(u) * np.minimum(abs(u), abs(v)), 0.0)

    funcs = {
        "common": lambda u, v: shared(u, v),
        "abstain": lambda u, v: np.where(u * v > 0, 0.0, -u),
        "cap": lambda u, v: shared(u, v) - u,
        "midpoint": lambda u, v: 0.5 * (v - u),
        "grow": lambda u, v: np.where(u * v > 0, v, 0.0),
        "dispute": lambda u, v: np.where(u * v <= 0, 0.5 * (v - u), 0.0),
    }
    summary = json.loads((OUT / "second_teacher.json").read_text())
    winners = []
    for which in ("zero", "earth", "both"):
        for fn, calc in funcs.items():
            name = fn + "_" + which
            report = {}
            change = {}
            for key, current in start.items():
                d = np.zeros_like(current)
                for arm in ("zero", "earth"):
                    if which not in ("both", arm):
                        continue
                    u = heads[arm][key]
                    v = (
                        u
                        + teacher[
                            "replace_"
                            + arm
                            + "_"
                            + ("fold" if key == "matched" else key)
                        ]
                    )
                    d += calc(u, v)
                if key == "test":
                    pred = odds(teacher["parent"])
                    report[key] = int(((pred >= 0) != (pred + d >= 0)).sum())
                else:
                    mask = {"fold": known, "alt": np.ones_like(known), "matched": mb}[
                        key
                    ]
                    report[key] = table(
                        y, expit(odds(baselines[key]) + current), d, mask
                    )
                if key != "matched":
                    change[name + "_" + key] = d
            summary[name] = report
            print(
                name,
                report["fold"]["net"],
                report["alt"]["net"],
                report["matched"]["net"],
                report["test"],
            )
            if (
                report["fold"]["net"] >= 0
                and report["alt"]["net"] >= 0
                and report["test"] > 0
            ):
                winners.append(name)
                teacher.update(change)
    print("selected", winners)
    np.savez_compressed(OUT / "second_teacher.npz", **teacher)
    (OUT / "second_teacher.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
        combine()
