"""Present identical charge information in a service-specific orthogonal basis."""
import argparse
import json
import sys

import numpy as np
from scipy.special import expit, logit
import torch

from run import ROOT, DESIGN, load_manifest, model_factory
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load_cluster

FEES = ["FoodCourt", "ShoppingMall", "RoomService", "Spa", "VRDeck"]


def views(fields):
    # These partitions compare retail with personal services, then split each branch.
    axes = np.array([[1, 1, 1, 1, 1], [3, 3, -2, -2, -2], [1, -1, 0, 0, 0],
                     [0, 0, 2, -1, -1], [0, 0, 0, 1, -1]], dtype=float)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    np.testing.assert_allclose(axes @ axes.T, np.eye(5), atol=1e-12)
    rng = np.random.default_rng(1467)
    rotate, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    random_axes = np.vstack([axes[0], rotate @ axes[1:]])
    charges = np.log1p(fields[FEES].fillna(0).to_numpy())
    base = fields.drop(columns=FEES).copy()
    for name in FEES:
        base[name + "Unrecorded"] = fields[name].isna().to_numpy(dtype=float)
    tables = {}
    for key, matrix in (("components", np.eye(5)), ("balances", axes), ("random_balances", random_axes)):
        values = charges @ matrix.T
        np.testing.assert_allclose(values @ matrix, charges, atol=1e-12)
        x = base.copy()
        for j in range(5):
            x[f"ChargeComponent{j+1}"] = values[:, j]
        tables[key] = x
    return tables


def measure(base, revised, y):
    changed = (base >= .5) != (revised >= .5)
    right = (revised >= .5) == y
    return dict(rows=len(y), correct=int(right.sum()), fixed=int((changed & right).sum()),
                harmed=int((changed & ~right).sum()),
                log_loss=float(-np.log(np.where(y, revised, 1-revised).clip(1.e-8)).mean()))


def run(all_folds):
    torch.set_num_threads(2)
    factory = model_factory("causilo")
    frame, y, group, ids = load_manifest()
    tables = views(frame)
    roster, labels, parent, known, later = load_cluster()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(y, labels)
    n = len(y)
    with np.load(DESIGN / "design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        fold, reserved = d["folds"][0], d["reserved"]
    cache, report = ROOT / "artifacts/causilo_charge_balances_d02", ROOT / "reports/causilo_charge_balances_d02"
    cache.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    stats = {}
    for k in ((4, 0, 1, 2, 3) if all_folds else (4, 0)):
        train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
        query = np.flatnonzero(known & (fold[:n] == k))
        assert not np.isin(group[train], group[np.r_[query, np.flatnonzero(later)]]).any()
        probs = {}
        for key, x in tables.items():
            path = cache / f"fold{k}_{key}.npz"
            if not path.exists():
                model = factory()
                model.fit(x.iloc[train], y[train])
                result = model.predict_proba(x.iloc[query])[:, 1]
                np.savez_compressed(path, train=train, ids=ids[query], p=result)
                del model
            with np.load(path) as d:
                np.testing.assert_array_equal(train, d["train"])
                np.testing.assert_array_equal(ids[query], d["ids"])
                probs[key] = d["p"]
        real = probs["balances"]
        current = parent[query]
        out = {"baseline": measure(current, current, y[query])}
        for tag in ("components", "random_balances"):
            other = probs[tag]
            inc, l0, l1 = (logit(np.clip(p, 1e-7, 1-1e-7)) for p in (current, other, real))
            out[f"balance_vs_{tag}"] = measure(other, real, y[query])
            out[f"half_vs_{tag}"] = measure(current, expit(inc+.5*(l1-l0)), y[query])
        stats[k] = out
        print(k, out, flush=True)
    name = "all" if all_folds else "pilot"
    (report / f"{name}.json").write_text(json.dumps(dict(reference=59258194,
        design="All three inputs contain the same log1p charge values and explicit missing indicators. "
               "The structured orthonormal coordinates compare retail/dining vs personal services, then services "
               "within each branch. The placebo rotates the four contrasts while keeping the same total log component. "
               "Training rows, model, seed, original total charge, and all other fields are matched.",
        results=stats), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)
