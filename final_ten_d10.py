"""Reproducible final ten experiments, using archived booking-held native forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from kaggle_workflow import sha256, validate_submission
from scored_partner_incumbent import load
from experiments.causilo_full_control_d03.run import load_validation, load_test
from experiments.scored_ancestry_refit_d06.run import data as ancestry_data

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts/final_ten_d10"
REPORT = ROOT / "reports/final_ten_d10"
NATIVE = ["population", "regional4", "regional8", "tabicl_region", "tabicl_ordinary",
          "joint4096", "sample2048"]


def odds(p):
    return logit(np.clip(p, 1e-5, 1 - 1e-5))


def source():
    ids, y, parent, known, late = load()
    n = len(y)
    _, population, _, fold = load_validation(ids, y, known)
    _, population_test, _ = load_test(ids, n)
    native = np.full((len(ids), len(NATIVE)), np.nan)
    native[:, 0] = np.r_[population, population_test]
    fingerprints = {}
    for tag in [f"fold{k}" for k in range(5)] + ["full"]:
        file = ROOT / "artifacts/regional_overlap_d04" / f"{tag}.npz"
        fingerprints[str(file.relative_to(ROOT))] = sha256(file)
        with np.load(file) as z:
            q = z["query"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            native[q, 1:5] = np.array([z[k] for k in ["ca4", "ca8", "ti4", "ti_ordinary"]]).T
        file = ROOT / "artifacts/causilo_joint_4096_d05" / f"{tag}.npz"
        fingerprints[str(file.relative_to(ROOT))] = sha256(file)
        with np.load(file) as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert not np.intersect1d(ids[z["t"]].astype("U4"), ids[q].astype("U4")).size
            native[q, 5:7] = z["p"].T
    ai, ay, members, increments, ak, al, _ = ancestry_data()
    for actual, expected in [(ai, ids), (ay, y), (ak, known), (al, late)]:
        np.testing.assert_array_equal(actual, expected)
    raw = pd.concat([pd.read_csv(ROOT / "data/official" / f"{p}.csv")
                     for p in ["train", "test"]], ignore_index=True)
    fees = raw[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].fillna(0)
    cryo = raw.CryoSleep.eq(True).to_numpy()
    both = (fees[["RoomService", "Spa", "VRDeck"]].sum(axis=1).gt(0)
            & fees[["FoodCourt", "ShoppingMall"]].sum(axis=1).gt(0)).to_numpy()
    cell = np.where(cryo, 0, np.where(fees.sum(axis=1).eq(0), 1, np.where(both, 2, 3)))
    np.testing.assert_array_equal(np.isfinite(native[:n]).all(1), known)
    assert np.isfinite(native[n:]).all()
    return dict(ids=ids, y=y, parent=parent, known=known, late=late, fold=fold,
                native=native, cell=cell, members=members, increments=increments,
                sources_json=json.dumps(fingerprints, sort_keys=True))


def features(parent, native, cell, mode):
    delta = odds(native) - odds(parent)[:, None]
    if mode == "accuracy":
        return np.c_[np.ones(len(parent)), delta]
    if mode == "states":
        return np.c_[delta, *[delta * (cell == k)[:, None] for k in range(4)]]
    return delta


def fit(x, offset, y, mode):
    def objective(w):
        score = offset + x @ w
        if mode == "accuracy":
            sign = 2 * y.astype(float) - 1
            right = expit(sign * score / .3)
            return (np.mean(1 - right) + .025 * (w @ w),
                    -(x.T @ (sign * right * (1 - right))) / (len(y) * .3) + .05 * w)
        return (np.mean(np.logaddexp(0, score) - y * score) + .01 * (w @ w),
                x.T @ (expit(score) - y) / len(y) + .02 * w)
    res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   bounds=[(-.5, .5)] * x.shape[1] if mode == "accuracy" else None,
                   options={"maxiter": 400, "ftol": 1e-11})
    assert res.success, res.message
    return res.x


def learn(s, mode):
    n = len(s["y"])
    x = features(s["parent"], s["native"], s["cell"], mode)
    offset = odds(s["parent"])
    held = np.full(n, np.nan)
    heads = []
    for k in range(5):
        q = np.flatnonzero(s["known"] & (s["fold"] == k))
        groups = s["ids"][q].astype("U4")
        for tr, va in GroupKFold(3, shuffle=True, random_state=1210).split(q, groups=groups):
            assert not np.intersect1d(groups[tr], groups[va]).size
            w = fit(x[q[tr]], offset[q[tr]], s["y"][q[tr]], mode)
            held[q[va]] = expit(offset[q[va]] + x[q[va]] @ w)
        heads.append(fit(x[q], offset[q], s["y"][q], mode))
    heads = np.array(heads)
    test = expit(offset[n:, None] + x[n:] @ heads.T).mean(1)
    return np.r_[held, test], heads


def ancestry(s, factor):
    # Keep the four-way arithmetic average and the final partner increment intact.
    log_members = logit(np.clip(s["members"], 1e-12, 1 - 1e-12))
    center = s["members"].mean(1)
    revised = expit(log_members + (factor - 1) * s["increments"][:, :6].sum(1)[:, None]).mean(1)
    return expit(logit(np.clip(revised, 1e-12, 1 - 1e-12))
                 + logit(np.clip(s["parent"], 1e-12, 1 - 1e-12))
                 - logit(np.clip(center, 1e-12, 1 - 1e-12)))


def replay(z):
    name = str(z["recipe"])
    p, native = z["parent"], z["native"]
    if name in ("ancestry150", "ancestry050"):
        return ancestry(z, 1.5 if name == "ancestry150" else .5)
    if name == "long_half":
        return (p + native[:, 5]) / 2
    if name == "long_native":
        return native[:, 5]
    if name == "long_replace":
        return expit(odds(p) + .5 * (odds(native[:, 5]) - odds(native[:, 2])))
    if name in ("accuracy", "global", "states"):
        x = features(p, native, z["cell"], name)
        return expit(odds(p)[:, None] + x @ z["heads"].T).mean(1)
    if name == "mean":
        return z["components"].mean(0)
    if name == "blend":
        return (1 - float(z["weight"])) * p + float(z["weight"]) * z["other"]
    if name == "threshold":
        return expit(odds(p) - logit(float(z["threshold"])))
    raise ValueError(name)


def metrics(s, p):
    n = len(s["y"])
    target = s["y"]
    before = (s["parent"][:n] >= .5) == target
    after = (p[:n] >= .5) == target
    out = {}
    for name, mask in [("overall", s["known"]), ("later", s["late"])] + [
            (f"fold{k}", s["known"] & (s["fold"] == k)) for k in range(5)]:
        out[name] = dict(rows=int(mask.sum()), correct=int(after[mask].sum()),
                         fixed=int(np.sum(mask & after & ~before)),
                         harmed=int(np.sum(mask & before & ~after)),
                         net=int(after[mask].sum() - before[mask].sum()),
                         logloss=float(log_loss(target[mask], p[:n][mask])))
    out["test_changes"] = int(np.sum((p[n:] >= .5) != (s["parent"][n:] >= .5)))
    return out


def export(s, name, recipe, scores, **extra):
    n = len(s["y"])
    version = "final10_d10_" + name
    proposal = "proposal_" + version
    folder, report = ROOT / "artifacts" / proposal, ROOT / "reports" / proposal
    for p in [folder, report]:
        p.mkdir(exist_ok=True)
    packet = {k: s[k][n:] for k in ["ids", "parent", "native", "cell", "members", "increments"]}
    packet.update(recipe=recipe, **extra)
    np.testing.assert_allclose(replay(packet), scores[n:], atol=1e-14, rtol=0)
    model = folder / "prediction_packet.npz"
    if model.exists():
        with np.load(model) as old:
            np.testing.assert_array_equal(replay(old), scores[n:])
    else:
        np.savez_compressed(model, **packet)
    with np.load(model) as saved:
        restored = replay(saved)
    np.testing.assert_array_equal(restored, scores[n:])
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=s["ids"][n:], Transported=scores[n:] >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=s["ids"][n:], probability=scores[n:], reload_probability=restored)).to_csv(
        folder / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"),
                    version=version, training_rows=n, model_sha256=sha256(model),
                    reload_difference=0, changed=int(np.sum((restored >= .5) != (s["parent"][n:] >= .5))))
    selection = dict(version=version, recipe=recipe, source_sha256=sha256(ART / "source.npz"),
                     source_files=json.loads(str(s["sources_json"])), metrics=metrics(s, scores),
                     authorization="User requested the final ten submissions, aiming for absolute rank <= 5.",
                     evidence="Exploration; historical incumbent selected repeatedly on these labels. "
                              "Learned heads validated within each original held booking fold. "
                              "Not an untouched test or a claim of stable superiority.")
    for p in [folder, report]:
        (p / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (p / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return {"proposal": proposal, **manifest, "metrics": selection["metrics"]}


def build():
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    s = source()
    np.savez_compressed(ART / "source.npz", **s)
    candidates = {"ancestry150": ancestry(s, 1.5), "long_half": (s["parent"] + s["native"][:, 5]) / 2,
                  "long_native": s["native"][:, 5],
                  "long_replace": expit(odds(s["parent"]) + .5 * (odds(s["native"][:, 5]) - odds(s["native"][:, 2])))}
    heads = {}
    for name in ["accuracy", "global", "states"]:
        candidates[name], heads[name] = learn(s, name)
    report = {}
    for name, scores in candidates.items():
        report[name] = export(s, name, name, scores, **({"heads": heads[name]} if name in heads else {}))
        print(name, report[name]["metrics"]["overall"], "changes", report[name]["changed"], flush=True)
    np.savez_compressed(ART / "candidates.npz", **candidates)
    (REPORT / "candidates.json").write_text(json.dumps(report, indent=2) + "\n")


def extend():
    """Freeze lower-ancestry and decision-threshold alternatives before scoring either."""
    with np.load(ART / "source.npz") as archive:
        s = dict(archive)
    with np.load(ART / "candidates.npz") as archive:
        candidates = dict(archive)
    report = json.loads((REPORT / "candidates.json").read_text())
    candidates["ancestry050"] = ancestry(s, .5)
    report["ancestry050"] = export(s, "ancestry050", "ancestry050", candidates["ancestry050"])
    for name, threshold in [("threshold525", .525), ("threshold575", .575)]:
        scores = expit(odds(s["parent"]) - logit(threshold))
        candidates[name] = scores
        report[name] = export(s, name, "threshold", scores, threshold=threshold)
    np.savez_compressed(ART / "candidates.npz", **candidates)
    (REPORT / "candidates.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ["ancestry050", "threshold525", "threshold575"]:
        print(name, report[name]["metrics"]["overall"], "changes", report[name]["changed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "extend"])
    args = parser.parse_args()
    with threadpool_limits(1):
        build() if args.action == "build" else extend()
