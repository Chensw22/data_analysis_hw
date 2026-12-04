"""Fit a new logistic readout on TabForestPFN's released transformer body."""
from pathlib import Path
import json
import shutil
import sys
from urllib.request import urlopen

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region

OUT, REPORT = ART/"tabforest_d04", ROOT/"reports/tabforest_d04"
SOURCE = OUT/"source"
CKPT = OUT/"tabforestpfn.pt"
DIGEST = "a2969acf2eaee33e92496bb03acd07a84c8f8a5f517aeb6508a1f3dfbb8c4229"
REV = "53114795d3c96f87348a7ccbb675665e9d3e5243"
AUTHOR = "https://raw.githubusercontent.com/FelixdenBreejen/TabForestPFN/" + REV
WEIGHT_URL = "https://huggingface.co/FelixdenBreejen/TabForestPFN/resolve/9c7138857460a25f86d20034cb034a7abf4230ac/tabforestpfn.pt"
FILES = {
    "tabularbench/data/preprocessor.py":"32fa778d322779a338afe6460899aee8fa7175e76f2eefe85d28677fa1bc6104",
    "tabularbench/models/foundation/embedding.py":"ba444584108a164f0e8d1fa63cd93f85ddec48056cfafefe6729ff99064037e0",
    "tabularbench/models/foundation/foundation_transformer.py":"e932c17122ad11d5a7d8cccda9cf65867cbf25671a8f350a41ac2eab53498855",
    "config/hyperparams/foundation/zeroshot_10k_mix.yaml":"43e19172d128bef52e805b19364165d29ed51a0a7a08d707a4903895f9003add",
}


def ensure(path, url, digest):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=90) as stream, tmp.open("wb") as sink:
            shutil.copyfileobj(stream, sink, 1<<20)
        assert sha256(tmp) == digest
        tmp.replace(path)
    assert sha256(path) == digest


def body():
    ensure(CKPT, WEIGHT_URL, DIGEST)
    for name, digest in FILES.items():
        ensure(SOURCE/name, AUTHOR+"/"+name, digest)
    sys.path[:0] = [str(SOURCE), str(OUT/"packages")]
    from tabularbench.models.foundation.foundation_transformer import FoundationTransformer
    model = FoundationTransformer(100, 10, 512, 12, 4, 0., True, False, "")
    state = torch.load(CKPT, weights_only=True, map_location="cpu", mmap=True)
    readout = {f"{module}.{param}" for module in ("final_layer_norm","final_layer1","final_layer2")
               for param in ("weight","bias")}
    used = set()
    for name in ("x_embedding", "y_embedding", "layers"):
        params = {k.removeprefix(name+"."): v for k,v in state.items() if k.startswith(name+".")}
        getattr(model, name).load_state_dict(params, strict=True)
        used.update(name+"."+k for k in params)
    assert len(used) == 148 and set(state) - used == readout
    evidence = dict(weight=WEIGHT_URL, digest=DIGEST, bytes=CKPT.stat().st_size, author_source=AUTHOR,
                    source_sha256=FILES, release="https://huggingface.co/FelixdenBreejen/TabForestPFN",
                    architecture_evidence=AUTHOR+"/config/hyperparams/foundation/zeroshot_10k_mix.yaml",
                    pretraining_reference=AUTHOR+"/README.md", loaded_body_tensors=len(used),
                    excluded_readout_parameters=sorted(readout), loguru="0.7.3",
                    readout="Capture query output from the twelfth post-attention/feed-forward block, before the published final projection. Fit a separate classifier from competition training bookings.")
    (REPORT/"release.json").write_text(json.dumps(evidence,indent=2)+"\n")
    return model.eval().requires_grad_(False).to("mps")


def matrix(x, y, train):
    from tabularbench.data.preprocessor import Preprocessor
    cat = x.select_dtypes(include=["object","string"]).fillna("<NA>").astype(str)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat.iloc[train])
    numeric = x.drop(columns=cat.columns)
    fill = numeric.iloc[train].median()
    arr = np.column_stack([numeric.fillna(fill),numeric.isna(),enc.transform(cat)]).astype(np.float32)
    assert np.isfinite(arr).all() and arr.shape[1] < 100
    prep = Preprocessor(100, True, True).fit(arr[train], y[train])
    result = prep.transform(arr)
    assert result.shape == (len(x), 100) and np.isfinite(result).all()
    return torch.from_numpy(result.astype("float32")).to("mps")


def hidden(model, x, labels, s, rows):
    buf = []
    def capture(module, args, result):
        buf.append(result[0, len(s):].detach().cpu().numpy().copy())
    hook = model.layers[-1]["layer_norm2"].register_forward_hook(capture)
    s_x = x[s][None]
    s_y = torch.from_numpy(labels.copy()).to("mps")[None]
    try:
        with torch.inference_mode():
            for i in range(0,len(rows),512):
                q = rows[i:i+512]
                model(s_x, s_y, x[q][None])
    finally:
        hook.remove()
    out = np.vstack(buf)
    assert out.shape == (len(rows),512) and np.isfinite(out).all()
    return out


def forecast(tag, ids, y):
    x, truth, roster, train, q, _, _, _, _ = inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    groups = np.array([s[:4] for s in ids])
    order = np.random.default_rng(441).permutation(np.unique(groups[train]))
    sizes = dict(zip(*np.unique(groups[train],return_counts=True)))
    limit = np.searchsorted(np.cumsum([sizes[g] for g in order]),512) + 1
    mask = np.isin(groups[train],order[:limit])
    anchor, readout = train[mask], train[~mask]
    assert 512 <= len(anchor) < 525 and not np.isin(groups[anchor],groups[readout]).any()
    assert not np.isin(groups[q],groups[train]).any()
    placebo = np.random.default_rng(7741).permutation(y[anchor])
    path = OUT/f"{tag}.npz"
    if not path.is_file():
        model = body()
        array = matrix(x,y,train)
        rows = np.r_[readout,q]
        probabilities, errors = [], []
        for label in (y[anchor],placebo):
            features = hidden(model, array, label, anchor, rows)
            probe = np.linspace(len(rows)-1,0,17,dtype=int)
            repeated = hidden(model, array, label, anchor, rows[probe])
            errors.append(float(np.max(np.abs(repeated-features[probe]))))
            np.testing.assert_allclose(repeated,features[probe],atol=4e-4,rtol=2e-4)
            learner = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1200))
            learner.fit(features[:len(readout)], y[readout])
            probabilities.append(learner.predict_proba(features[len(readout):])[:,1])
        assert not np.allclose(*probabilities)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[q], q=q, anchor=ids[anchor], readout=ids[readout],
                            labels=y[anchor], readout_labels=y[readout], placebo=placebo,
                            p=probabilities, repeat=errors, checkpoint=DIGEST)
        tmp.replace(path)
        del model, array
        torch.mps.empty_cache()
    with np.load(path) as z:
        for key, v in (("ids",ids[q]),("q",q),("anchor",ids[anchor]),("readout",ids[readout]),
                       ("labels",y[anchor]),("readout_labels",y[readout]),("placebo",placebo)):
            np.testing.assert_array_equal(z[key],v)
        assert z["checkpoint"].item()==DIGEST and np.isfinite(z["p"]).all()
        return q, *z["p"]


def main():
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.35)
    ids, y, champ, known, late = load_crossed_region()
    oof = np.full((3,len(y)),np.nan)
    report = dict(reference=59326492, folds={},
                  method="Transfer the 12-layer TabForestPFN body. Its 148 embedding/transformer tensors strictly match. Omit the entire published output head and fit a new standardized logistic readout on independent bookings. Compare real and permuted labels in the fixed 512-passenger context, with identical readout data, features, and regularization. Add one quarter of the within-body log odds contrast.",
                  gate="After two folds stop unless either native or transferred accuracy rises. After five require both to rise and late accuracy nonnegative or three positive folds.")
    for k in (4,0,1,2,3,"full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, real, null = forecast(tag, ids, y)
        pred = replay(champ[q],null,real,.25,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((pred>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],null,real,pred,report,version="rank_first_tabforest_readout",weight=.25)
            return
        oof[:,q] = [null,real,pred]
        obs = np.isfinite(oof[2])
        report["folds"][k]=dict(delta=comparison(y[q],champ[q],pred),native=comparison(y[q],null,real))
        report["native"]=comparison(y[obs],oof[0,obs],oof[1,obs])
        report["all"]=comparison(y[obs],champ[:len(y)][obs],oof[2,obs])
        report["later"]=comparison(y[late],champ[:len(y)][late],oof[2,late])
        gains=[report[key]["net"] for key in ("native","all")]
        stop=k==0 and max(gains)<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            positive=sum(f["delta"]["net"]>0 for f in report["folds"].values())
            stop=min(gains)<=0 or (report["later"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag, gains, report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
