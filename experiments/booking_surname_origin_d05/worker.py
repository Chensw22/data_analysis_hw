"""Predict transport counterfactually and jointly with a recovered home planet."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
from experiments.booking_surname_origin_d05.graph import graph, OUT, REPORT, PLANETS
from experiments.tabicl_receipt_auth_d05.worker import predict
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from kaggle_workflow import sha256


def run(tag, gdata, family):
    roster, g, _, _, _, obs, origin, null = gdata
    x, y, ids, t, q, anchor, *_ = inputs(tag)
    np.testing.assert_array_equal(ids, roster)
    s = anchor if family == "context" else t
    s = s[origin[s] >= 0]
    path = OUT / f"{tag}_{family}.npz"
    proto = sha256(REPORT / "protocol.json")
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["s"], s)
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert z["protocol"].item() == proto
        return
    train = x.iloc[s].copy()
    train["HomePlanet"] = PLANETS[origin[s]]
    forecast = x.iloc[q].copy()
    train["OriginallyMissingHome"] = (obs[s] < 0).astype(int)
    forecast["OriginallyMissingHome"] = (obs[q] < 0).astype(int)
    if family == "tree":
        for k in CATEGORIES:
            train[k] = train[k].fillna("__MISSING__").astype(str)
            forecast[k] = forecast[k].fillna("__MISSING__").astype(str)

    def fit(frame, labels, ask):
        if family == "context":
            return predict(frame, labels, ask, np.arange(len(ask)))
        cfg = SETTINGS | dict(loss_function="MultiClass" if len(np.unique(labels)) > 2 else "Logloss")
        model = CatBoostClassifier(**cfg)
        model.fit(frame, labels, cat_features=[c for c in frame if c in CATEGORIES])
        return model.predict_proba(ask)

    queries = pd.concat([forecast.assign(HomePlanet=planet) for planet in PLANETS], ignore_index=True)
    direct = fit(train, y[s], queries)[:, 1].reshape(3, len(q)).T
    joint_label = 3 * y[s].astype(int) + origin[s]
    np.testing.assert_array_equal(np.unique(joint_label), np.arange(6))
    joint = fit(train.drop(columns="HomePlanet"), joint_label, forecast.drop(columns="HomePlanet"))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        ids=ids[q],
        support=ids[s],
        labels=y[s],
        joint_labels=joint_label,
        direct=direct,
        joint=joint,
        origin=origin[q],
        null=null[q],
        observed=obs[q],
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, family, len(s), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = graph()
    with threadpool_limits(2):
        for tag in sys.argv[2:]:
            run(tag, data, sys.argv[1])
