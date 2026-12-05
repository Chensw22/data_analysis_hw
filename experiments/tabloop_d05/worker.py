"""Run the authors' recurrent classifier on the frozen ordinary passenger contexts."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
PACKAGE = ART / "tabloop_runtime_d05"
MODEL = ART / "pretrained/tabloop-u234"
OUT = ART / "tabloop_d05"
sys.path[:0] = [str(PACKAGE), str(ROOT), str(MODEL)]
import torch
import numpy as np
import tabicl
from importlib.metadata import distributions
from threadpoolctl import threadpool_limits
from kaggle_workflow import sha256
from experiments.tabicl_hierarchical_regions_d04.worker import inputs

from experiments.tabloop_d05.source import FILES


def context(tag, x, y, ids, s, q, depths):
    from inference import load_classifier
    from looped_patch import set_eval_loops

    path = OUT / f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for key, val in (
                ("training", ids[s]),
                ("targets", y[s]),
                ("ids", ids[q]),
                ("q", q),
                ("depths", depths),
            ):
                np.testing.assert_array_equal(z[key], val)
        return
    model = load_classifier(
        loops=6,
        device="cpu",
        n_estimators=4,
        batch_size=1,
        random_state=441,
        n_jobs=1,
        kv_cache=False,
        use_amp=False,
        use_fa3=False,
    )
    model.fit(x.iloc[s], y[s])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    enc = model.model_.icl_predictor.tf_icl
    assert len(enc.blocks) == 4 and enc.injection and not enc.training
    probs = []
    for depth in depths:
        set_eval_loops(model.model_, depth)
        chunks = [model.predict_proba(x.iloc[q[i : i + 512]])[:, 1] for i in range(0, len(q), 512)]
        p = np.concatenate(chunks) if chunks else np.empty(0)
        assert (
            (not len(q) or enc.last_loops == depth) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        )
        probs.append(p.astype(float))
        print(tag, depth, len(q), flush=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        q=q,
        ids=ids[q],
        training=ids[s],
        targets=y[s],
        depths=depths,
        p=probs,
        weight=FILES["stage3-10k.ckpt"],
        parameters=sum(a.numel() for a in model.model_.parameters()),
    )
    tmp.replace(path)


def run(tag, regions):
    x, y, ids, t, q, s, *_ = inputs(tag)
    if not regions:
        context(tag + "_loop", x, y, ids, s, q, [6, 3] if tag in ("fold4", "fold0") else [6])
        return
    with np.load(ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["train"], t)
        np.testing.assert_array_equal(z["q"], q)
        for c, support in enumerate(z["supports"][0]):
            assert np.isin(support, t).all() and len(np.unique(support)) == 2048
            context(f"{tag}_region{c}", x, y, ids, support, q[z["assignments"][0] == c], [6])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    assert Path(tabicl.__file__).resolve().is_relative_to(PACKAGE)
    assert [
        d.version for d in distributions(path=[str(PACKAGE)]) if d.metadata["Name"].lower() == "tabicl"
    ] == ["2.1.1"]
    for name, digest in FILES.items():
        assert sha256(MODEL / name) == digest
    assert json.loads((MODEL / "looped_config.json").read_text())["eval_loops"] == 6
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in (arg for arg in sys.argv[1:] if arg != "--regions"):
            run(tag, "--regions" in sys.argv)
