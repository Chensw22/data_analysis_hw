"""Test AutoGluon's synthetic-pretrained TabPFNMix on the ordinary labeled contexts."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
import resource
import sys
import time
from urllib.request import urlopen

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Keep the official AG 1.5.0 wheel environment; torch and hub are already installed in the other environment.
sys.path.append(str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages"))
import numpy as np
import pandas as pd
import torch
from autogluon.tabular.models.tabpfnmix.tabpfnmix_model import TabPFNMixModel
from safetensors import safe_open
from threadpoolctl import threadpool_limits

from experiments.tababax_probe_d03.run import paired, read_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region

OUT = ART / "tabpfnmix_d04"
REPORT = ROOT / "reports" / OUT.name
REPO = "autogluon/tabpfn-mix-1.0-classifier"
REV = "80a938af912a56967e8a62b8d36efba98adc116c"
WEIGHT = "model.safetensors"
DIGEST = "8c271850e1f988f2c23975999c655c223f017675c876b33a7e95f58ab9676719"
CONFIG_SHA = "3f1bed1df9827d9353855b539e487b480a5cb0044b98cae8bb70b1e39275e834"


def fetch():
    meta_url = f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"
    with urlopen(meta_url, timeout=40) as stream:
        meta = json.load(stream)
    weight, = [item for item in meta["siblings"] if item["rfilename"] == WEIGHT]
    assert meta["sha"] == REV and meta["cardData"]["license"] == "apache-2.0"
    assert weight["lfs"]["sha256"] == DIGEST and weight["size"] == 155824784
    for name, expected in [(WEIGHT, DIGEST), ("config.json", CONFIG_SHA)]:
        final = OUT / name
        if not final.exists():
            part = OUT / (name + ".part")
            with urlopen(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", timeout=180) as source, part.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            assert sha256(part) == expected
            part.replace(final)
        assert sha256(final) == expected
    model_dir = Path(sys.modules[TabPFNMixModel.__module__].__file__).parent
    sources = {str(path.relative_to(model_dir)): sha256(path) for path in sorted(model_dir.rglob("*.py"))}
    assert version("autogluon.tabular") == "1.5.0"
    release = dict(model=REPO, revision=REV, model_card=f"https://huggingface.co/{REPO}/blob/{REV}/README.md",
                   license=meta["cardData"]["license"], weights_sha256=DIGEST, config_sha256=CONFIG_SHA,
                   bytes=weight["size"], hf_metadata=meta_url, pretraining="Purely synthetic mixture of random classifiers per model card.",
                   author_related_paper="https://arxiv.org/abs/2405.13396",
                   author_source="https://github.com/autogluon/autogluon/tree/d41bd33c3119f6bc8cf94c66f9502a8d0bf281f7/tabular/src/autogluon/tabular/models/tabpfnmix",
                   autogluon=version("autogluon.tabular"), author_module_hashes=sources)
    (REPORT / "release.json").write_text(json.dumps(release, indent=2) + "\n")


def run(fold, smoke):
    x, y, ids, support, query = read_rows(fold)
    if smoke:
        support = support[np.linspace(0, len(support) - 1, 80, dtype=int)]
        query = query[np.linspace(0, len(query) - 1, 24, dtype=int)]
    assert sha256(OUT / WEIGHT) == DIGEST
    train, ask = x.iloc[support].copy(), x.iloc[query].copy()
    schema = {}
    for col in train.select_dtypes(include=["object", "string"]):
        categories = sorted(train[col].dropna().unique().tolist())
        schema[col] = categories
        dtype = pd.CategoricalDtype(categories=categories)
        train[col], ask[col] = train[col].astype(dtype), ask[col].astype(dtype)
    start = time.monotonic()
    model = TabPFNMixModel(path=str(OUT), name="frozen", problem_type="binary", eval_metric="accuracy",
                           hyperparameters=dict(model_path_classifier=str(OUT), n_ensembles=1, max_epochs=0,
                                                max_samples_support=2048, max_samples_query=256, random_state=441,
                                                # AG assumes 50 model copies during training even at zero epochs.
                                                **{"ag.max_memory_usage_ratio": 4}))
    model.fit(X=train, y=pd.Series(y[support], index=train.index), num_cpus=1, num_gpus=0)
    native = model.model
    assert native.X_.shape == (len(support), x.shape[1]) and native.trainer.cfg.device == "cpu"
    np.testing.assert_array_equal(native.y_, y[support])
    # The HF mixin may allow non-strict loads. Verify all fetched tensors against all actual model parameters.
    params = native.trainer.model.state_dict()
    with safe_open(OUT / WEIGHT, "pt", device="cpu") as weight:
        assert set(weight.keys()) == set(params)
        assert all(torch.equal(params[key], weight.get_tensor(key)) for key in params)
    p = np.asarray(model.predict_proba(ask), dtype=float)
    assert p.shape == (len(ask),) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)) and np.ptp(p) > 0
    if smoke:
        np.testing.assert_allclose(p, model.predict_proba(ask.iloc[::-1])[::-1], atol=3e-5, rtol=0)
    path = OUT / ("smoke.npz" if smoke else f"fold{fold}.npz")
    np.savez_compressed(path, support=support, query=query, support_ids=ids[support], query_ids=ids[query],
                        support_labels=y[support], probability=p, checkpoint_sha256=DIGEST,
                        schema=json.dumps(schema), features=np.array(x.columns, dtype=str),
                        seconds=time.monotonic()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(path.name, len(query), flush=True)


def summarize():
    ids, y, parent, known, late = load_crossed_region()
    reference_meta = json.loads((ROOT / "reports/tabicl_four_view_d03/results.json").read_text())
    assert reference_meta["members"] == 4 and reference_meta["device"] == "cpu"
    folds = {}
    panels = []
    metrics = (("vs_tabicl_1", 1, 3), ("vs_tabicl_4", 2, 3), ("transferred_vs_59326492", 4, 5))
    for fold in (4, 0):
        tag = f"fold{fold}"
        source = ART / f"tabicl_cluster_context_d02/{tag}_ordinary.npz"
        with np.load(OUT / f"{tag}.npz") as a, np.load(ART / f"tabicl_four_view_d03/{tag}_ordinary.npz") as b, \
                np.load(ART / f"tababax_probe_d03/{tag}_tabicl.npz") as c, np.load(source) as s:
            q = a["query"]
            for packet in (b, c):
                np.testing.assert_array_equal(q, packet["query"])
            np.testing.assert_array_equal(a["support"], c["support"])
            np.testing.assert_array_equal(a["support_ids"], s["support_ids"])
            np.testing.assert_array_equal(a["query_ids"], ids[q])
            np.testing.assert_array_equal(a["support_labels"], y[a["support"]])
            assert known[q].all() and (late[q] == (fold == 4)).all()
            assert b["source_hash"].item() == sha256(source)
            assert str(b["device"]) == "cpu"
            adjusted = replay(parent[q], b["p"], a["probability"], .5, 1e-7)
            panel = np.column_stack((y[q], c["p"], b["p"], a["probability"], parent[q], adjusted))
            panels.append(panel)
            folds[tag] = dict(scores={k: paired(panel[:, 0], panel[:, lo], panel[:, hi]) for k, lo, hi in metrics},
                              seconds=float(a["seconds"]), peak_mib=float(a["peak_mib"]), sha256=sha256(OUT / f"{tag}.npz"))
    panel = np.concatenate(panels)
    pooled = {k: paired(panel[:, 0], panel[:, lo], panel[:, hi]) for k, lo, hi in metrics}
    report = dict(folds=folds, pooled=pooled, rule="Native vs one member and half-difference transfer vs scored parent must both have positive pooled net correct to expand.",
                  passes=pooled["vs_tabicl_1"]["net"] > 0 and pooled["transferred_vs_59326492"]["net"] > 0)
    (REPORT / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k:(v["repairs"], v["harms"]) for k,v in pooled.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "smoke", "fold", "summarize"])
    parser.add_argument("--fold", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.action == "fetch":
            fetch()
        elif args.action == "summarize":
            summarize()
        else:
            run(args.fold, args.action == "smoke")
