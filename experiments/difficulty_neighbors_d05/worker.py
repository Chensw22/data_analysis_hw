"""Replace context rows within fixed outcome-by-difficulty groups using subclass-sensitive representations."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_label_sensitive_distance_d04.run import normalized_pcs
from experiments.tabicl_nested_reliability_d04.run import native
from experiments.tabicl_row_representation_d03.run import estimator, representations
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "difficulty_neighbors_d05"


def replace(t, s, code, space):
    inside = np.isin(t, s)
    selected = inside.copy()
    for c in range(4):
        included = np.flatnonzero(inside & (code == c))
        outside = np.flatnonzero(~inside & (code == c))
        count = min(len(included) // 4, len(outside))
        if not count:
            continue
        distance = np.sum((space - space[included].mean(0)) ** 2, axis=1)
        remove = included[np.argsort(distance[included], kind="stable")[-count:]]
        insert = outside[np.argsort(distance[outside], kind="stable")[:count]]
        selected[remove] = False
        selected[insert] = True
    np.testing.assert_array_equal(
        np.bincount(code[inside], minlength=4), np.bincount(code[selected], minlength=4)
    )
    return t[selected]


def run(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    teacher = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with np.load(teacher) as z:
        np.testing.assert_array_equal(z["support"], ids[t])
        margins = (2 * y[t].astype(int) - 1) * logit(z["scores"].clip(1e-7, 1 - 1e-7))
    anchorfile = ART / "risk_subclasses_d05" / f"{tag}_balanced.npz"
    with np.load(anchorfile) as z:
        np.testing.assert_array_equal(z["s"], s)
        labels = z["labels"]
        strata = 2 * y[t].astype(int) + (margins < z["thresholds"][y[t].astype(int)])
        np.testing.assert_array_equal(strata[np.searchsorted(t, s)], labels[0])
    geometry = ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz"
    with np.load(geometry) as z:
        np.testing.assert_array_equal(z["q"], q)
        np.testing.assert_array_equal(z["train"], t)
        supports, route = z["supports"][0], z["assignments"][0]
    path = OUT / f"{tag}_plan.npz"
    if not path.exists():
        embeddings = []
        for enc in labels:
            model = estimator(1, "repr")
            model.fit(x.iloc[s], enc)
            np.testing.assert_array_equal(model.classes_, np.arange(4))
            embeddings.append(representations(model, x, t))
        coords, _ = normalized_pcs(embeddings[0] - embeddings[1], len(t))
        rng = np.random.default_rng(441)
        shuffled = coords.copy()
        for c in range(4):
            idx = np.flatnonzero(strata == c)
            shuffled[idx] = coords[rng.permutation(idx)]
        plans = np.array([[replace(t, old, strata, v) for old in supports] for v in (coords, shuffled)])
        overlap = [[len(np.intersect1d(old, new)) for old, new in zip(supports, arm)] for arm in plans]
        np.testing.assert_array_equal(overlap[0], overlap[1])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            ids=ids[q],
            strata=strata,
            plans=plans,
            overlap=overlap,
            route=route,
            source=sha256(geometry),
            anchor_sha=sha256(anchorfile),
        )
        tmp.replace(path)
    with np.load(path) as z:
        assert z["source"].item() == sha256(geometry) and z["anchor_sha"].item() == sha256(anchorfile)
        np.testing.assert_array_equal(z["strata"], strata)
        np.testing.assert_array_equal(z["route"], route)
        plans = z["plans"]
    for arm, plan in enumerate(plans):
        for c, sub in enumerate(plan):
            assert len(np.unique(sub)) == 2048 and np.isin(sub, t).all()
            native(OUT / f"{tag}_{arm}_{c}.npz", x, y, ids, sub, q[route == c])
    print(tag, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
