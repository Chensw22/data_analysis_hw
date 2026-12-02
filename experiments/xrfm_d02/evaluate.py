"""Evaluate the released recursive feature machine and its unadapted kernel."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from scored_context_incumbent import load

CACHE = ROOT / "artifacts/xrfm_d02"
WHEEL = "https://files.pythonhosted.org/packages/2f/76/c6797abf7dc6a8b69d20546886c5d16651bede59416c6dc614ffe0d05d89/xrfm-0.4.5-py3-none-any.whl"
DIGEST = "a75ed05f6be72e76d22546fa6594e4aa2d27734763a7155111a89c4d27ccb604"
CATS = ["HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"]
BILLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck", "TotalPaid"]


def package():
    destination = CACHE / "packages"
    if not (destination / "xrfm/__init__.py").is_file():
        with urllib.request.urlopen(WHEEL, timeout=30) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == DIGEST
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(destination)
    sys.path.insert(0, str(destination))
    from xrfm import xRFM
    return xRFM


def encode(frame, train):
    numeric = frame.drop(columns=CATS).copy()
    numeric[BILLS] = np.log1p(numeric[BILLS])
    imputer = SimpleImputer(strategy="median").fit(numeric.iloc[train])
    filled = imputer.transform(numeric)
    scaled = StandardScaler().fit(filled[train]).transform(filled)
    missing = numeric.isna().to_numpy(dtype=np.float32)
    numeric_block = np.c_[scaled, missing]
    string = frame[CATS].fillna("unrecorded").to_numpy(dtype=str)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(string[train])
    starts = np.cumsum([numeric_block.shape[1]] + [len(cat) for cat in encoder.categories_])
    categorical = dict(numerical_indices=torch.arange(numeric_block.shape[1]),
                       categorical_indices=[torch.arange(left, right) for left, right in zip(starts[:-1], starts[1:])],
                       categorical_vectors=[torch.eye(len(cat)) for cat in encoder.categories_])
    return np.c_[numeric_block, encoder.transform(string)].astype(np.float32), categorical


def measure(before, after, y):
    right = (after >= .5) == y
    changed = (after >= .5) != (before >= .5)
    return dict(rows=len(y), correct=int(right.sum()), fixed=int((changed & right).sum()),
                harmed=int((changed & ~right).sum()),
                log_loss=float(-np.log(np.where(y, after, 1-after).clip(1.e-8)).mean()))


def run(all_folds):
    xrfm = package()
    frame, y, group, ids = load_manifest()
    check, truth, parent, known, later = load()
    np.testing.assert_array_equal(check, ids)
    np.testing.assert_array_equal(y, truth)
    n = len(y)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds, reserved = z["folds"][0], z["reserved"]
    result = {}
    for k in ((4, 0, 1, 2, 3) if all_folds else (4, 0)):
        train = np.flatnonzero(~reserved[:n] & (folds[:n] != k))
        query = np.flatnonzero(known & (folds[:n] == k))
        outer = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=3418)
        fit, val = (train[rows] for rows in next(outer.split(train, groups=group[train])))
        assert not np.isin(group[fit], group[val]).any()
        assert not np.isin(group[train], group[np.r_[query, np.flatnonzero(later)]]).any()
        x, info = encode(frame, fit)
        probabilities = {}
        for tag, iterations in (("fixed", 0), ("learned", 3)):
            path = CACHE / f"fold{k}_{tag}.npz"
            if not path.exists():
                params = dict(model=dict(kernel="l2", bandwidth=10., exponent=1., diag=False,
                                         bandwidth_mode="constant"),
                              fit=dict(reg=.001, iters=iterations, early_stop_rfm=True, verbose=False))
                estimator = xrfm(rfm_params=params, device=torch.device("cpu"), tuning_metric="brier",
                                 categorical_info=info, max_leaf_size=2400, random_state=441,
                                 n_threads=2, verbose=False)
                estimator.fit(x[fit], y[fit], x[val], y[val])
                p = np.asarray(estimator.predict_proba(x[query]))
                assert p.shape == (len(query), 2)
                np.testing.assert_allclose(p.sum(axis=1), 1., atol=1.e-5)
                np.savez_compressed(path, fit=fit, val=val, ids=ids[query], p=p[:, 1])
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["fit"], fit)
                np.testing.assert_array_equal(saved["val"], val)
                np.testing.assert_array_equal(saved["ids"], ids[query])
                probabilities[tag] = saved["p"]
        fixed, learned = probabilities["fixed"], probabilities["learned"]
        before = parent[query]
        anchor_logit, fixed_logit, learned_logit = (logit(p.clip(1.e-5, 1-1.e-5)) for p in (before, fixed, learned))
        deltas = dict(original=(before, before), fixed=(fixed, fixed), learned=(fixed, learned),
                      quarter_mix=(before, expit(.75 * anchor_logit + .25 * learned_logit)),
                      half_metric_update=(before, expit(anchor_logit + .5 * (learned_logit - fixed_logit))))
        result[k] = {name: measure(a, b, y[query]) for name, (a, b) in deltas.items()}
        print(k, result[k], flush=True)
    report = ROOT / "reports/xrfm_d02"
    report.mkdir(exist_ok=True)
    name = "all" if all_folds else "pilot"
    (report / f"{name}.json").write_text(json.dumps(dict(package="xrfm==0.4.5", wheel_sha256=DIGEST,
        implementation="https://github.com/dmbeaglehole/xRFM", reference=59257434,
        design="Use a separate inner 15% of whole bookings for native RFM tuning. Numerical scaling, imputation and "
               "one-hot encodings fit on the inner training bookings. Same tree setup and split seed for frozen-kernel "
               "and 3-iteration gradient-metric regimes. The later cohort is historically reused.", results=result), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)
