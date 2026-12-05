"""Repair HomePlanet in the ordinary classifier's training support and query separately."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from experiments.booking_surname_origin_d05.graph import graph, OUT, REPORT, PLANETS
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256


def run(tag, family, data):
    roster, _, _, _, _, obs, home, sham = data
    x, y, ids, t, q, anchor, *_ = inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    s = t if family == "tree" else anchor
    dest = OUT / f"{tag}_refit_{family}.npz"
    protocol = sha256(REPORT / "refit_protocol.json")
    if dest.is_file():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["support"], ids[s])
            np.testing.assert_array_equal(z["q"], q)
            assert z["protocol"].item() == protocol
        return
    active = (obs < 0) & (home >= 0)
    frames = [x]
    for source in (home, sham):
        table = x.copy()
        table.loc[active, "HomePlanet"] = PLANETS[source[active]]
        frames.append(table)
    if family == "tree":
        for table in frames:
            for field in CATEGORIES:
                table[field] = table[field].fillna("__MISSING__").astype(str)
    subset = q[active[q]]
    ask = pd.concat([x.iloc[q], *(table.iloc[subset] for table in frames[1:])], ignore_index=True)
    predictions = []
    for table in frames:
        if family == "tree":
            model = CatBoostClassifier(**SETTINGS)
            model.fit(table.iloc[s], y[s], cat_features=[c for c in table if c in CATEGORIES])
        else:
            model = estimator(4, False)
            model.fit(table.iloc[s], y[s])
        np.testing.assert_array_equal(model.classes_, [0, 1])
        p = np.concatenate(
            [model.predict_proba(ask.iloc[i : i + 512])[:, 1] for i in range(0, len(ask), 512)]
        )
        base, real, null = np.split(p, [len(q), len(q) + len(subset)])
        variants = np.tile(base, (3, 1))
        variants[1:, active[q]] = [real, null]
        predictions.append(variants)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        support=ids[s],
        ids=ids[q],
        labels=y[s],
        active=active[q],
        home=home[q],
        sham=sham[q],
        p=predictions,
        protocol=protocol,
    )
    tmp.replace(dest)
    print(tag, family, len(subset), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = graph()
    with threadpool_limits(2):
        for tag in sys.argv[2:]:
            run(tag, sys.argv[1], data)
