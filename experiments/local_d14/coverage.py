"""Fill the four missing historical folds with the D12 category-order regional predictor."""

from pathlib import Path
from dataclasses import replace
import sys
import gc
from time import monotonic
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.antithetic_feature_signs_d11.run import sources, WEIGHT
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "artifacts/causilo_d02/packages"))
OUT = ROOT / "artifacts/local_d14"


def region(x, y, g, ids, tag, c, digest):
    from causilo import CausiloClassifier
    from causilo.v1_5.data.encoding import FeatureEncoder
    from causilo.v1_5.data.columns import CanonicalColumns
    from causilo.v1_5.data.ensemble import make_ensemble_plan

    dest = OUT / f"{tag}_{c}.npz"
    train, q, query_ids, old, source = sources(tag, c)
    np.testing.assert_array_equal(ids[q], query_ids)
    assert len(train) == 2048 and not np.intersect1d(g[train], g[q]).size
    if not len(q) or dest.exists():
        return
    start = monotonic()
    base = x.iloc[train]
    encoder, raw = FeatureEncoder.fit(base)
    order = CanonicalColumns.fit(raw, effective_rows=len(train))
    features = [x.columns[i] for i in encoder.categorical_columns]
    loc = [features.index(k) for k in ("HomePlanet", "Destination")]
    for j in loc:
        np.testing.assert_array_equal(np.unique(raw[np.isfinite(raw[:, j]), j]), [0, 1, 2])
    initial_fit, initial_transform = FeatureEncoder.fit, FeatureEncoder.transform

    def recode(z):
        z = z.copy()
        for j in loc:
            h = np.isfinite(z[:, j])
            z[h, j] = (z[h, j] + 1) % 3
        return z

    def fit(table, **kw):
        e, v = initial_fit(table, **kw)
        np.testing.assert_array_equal(v, raw)
        return e, recode(v)

    def transform(self, table, **kw):
        return recode(initial_transform(self, table, **kw))

    def plan(**kw):
        p = make_ensemble_plan(**kw)
        return replace(p, feature_signs=-p.feature_signs)

    m = CausiloClassifier(
        checkpoint_path=WEIGHT,
        device="cpu",
        n_estimators=8,
        random_state=441,
        max_context=2048,
        use_kv_cache=True,
    )
    with (
        patch.object(FeatureEncoder, "fit", side_effect=fit),
        patch.object(FeatureEncoder, "transform", transform),
    ):
        with (
            patch.object(CanonicalColumns, "fit", return_value=order),
            patch("causilo.v1_5.data.ensemble.make_ensemble_plan", plan),
        ):
            m.fit(base, y[train])
        state = m._engine.state.dataset
        original = make_ensemble_plan(
            n_features=order.n_groups, n_classes=2, n_estimators=8, random_state=441
        )
        np.testing.assert_array_equal(state.targets, y[train])
        np.testing.assert_array_equal(state.columns.order, order.order)
        np.testing.assert_array_equal(state.ensemble.feature_signs, -original.feature_signs[:, order.groups])
        np.testing.assert_array_equal(state.ensemble.class_permutations, original.class_permutations)
        assert state.ensemble.feature_views == (0, 0, 0, 0, 1, 1, 2, 2)
        p = np.concatenate([m.predict_proba(x.iloc[q[i : i + 64]])[:, 1] for i in range(0, len(q), 64)])
    assert np.isfinite(p).all()
    if tag == "fold4":
        with np.load(ROOT / f"artifacts/native_symmetry_d12/category_order/{tag}_{c}_1.npz") as ref:
            np.testing.assert_array_equal(ref["q"], q)
            np.testing.assert_allclose(p, ref["p"], atol=5e-6, rtol=0)
            print("calculation vs D12", np.max(abs(p - ref["p"])), flush=True)
    else:
        np.savez_compressed(
            dest, ids=ids[q], q=q, support=train, old=old, p=p, weight_sha256=digest, source=source
        )
    print(tag, c, len(q), round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_manifest()
    digest = sha256(WEIGHT)
    assert digest == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    todo = [("fold4", 0)] + [(f"fold{k}", j) for k in range(4) for j in range(6)]
    with threadpool_limits(3), patch("causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE", 2):
        for tag, j in todo:
            region(*data, tag, j, digest)
            gc.collect()
