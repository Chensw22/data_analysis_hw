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


def run(tag):
    from inference import load_classifier
    from looped_patch import set_eval_loops

    x, y, ids, t, q, s, *_ = inputs(tag)
    path = OUT / f"{tag}_loop.npz"
    depths = [6, 3] if tag in ("fold4", "fold0") else [6]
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
        p = np.concatenate([model.predict_proba(x.iloc[q[i : i + 512]])[:, 1] for i in range(0, len(q), 512)])
        assert enc.last_loops == depth and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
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
        for tag in sys.argv[1:]:
            run(tag)
