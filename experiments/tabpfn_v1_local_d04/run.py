"""Compare passenger-specific retrieval and a class-matched regional sample in original TabPFN."""
import json
from pathlib import Path
import sys
import typing
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabpfn_v1_local_d04.release import OUT, REPORT, WEIGHT, ensure_release
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as geometry
from scored_context_incumbent import load_crossed_region


def model_v1():
    ensure_release()
    sys.path.insert(0, str(OUT))
    # The 2022 implementation imported this standard-library type from PyTorch's namespace.
    with patch.object(torch.nn.modules.transformer, "Optional", typing.Optional, create=True):
        from tabpfn.scripts.model_builder import load_model_only_inference
    (_, _, model), config = load_model_only_inference(WEIGHT.parent, WEIGHT.name, "cpu")
    return model.eval().to("mps"), config


def features(x, train, config):
    from tabpfn.utils import normalize_data, normalize_by_used_features_f, remove_outliers
    categorical = x.select_dtypes(include=["object", "string"]).fillna("<NA>").astype(str)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categorical.iloc[train])
    numeric = x.drop(columns=categorical.columns)
    numeric = numeric.fillna(numeric.iloc[train].median())
    raw = np.column_stack([numeric, x[numeric.columns].isna(), encoder.transform(categorical)])
    valid = np.ptp(raw[train], axis=0) > 0
    rows = np.r_[train, np.arange(len(x))]
    data = torch.from_numpy(raw[rows][:,valid].astype(np.float32))[:, None]
    data = normalize_data(data, normalize_positions=len(train))
    data = remove_outliers(data, normalize_positions=len(train))[len(train):,0]
    width = int(config["num_features"])
    data = normalize_by_used_features_f(data, data.shape[1], width,
                                        normalize_with_sqrt=config.get("normalize_with_sqrt", False))
    assert torch.isfinite(data).all() and 0 < data.shape[1] <= width
    return torch.nn.functional.pad(data, (0,width-data.shape[1]))


def draw(order, group, y, target=None):
    remaining = None if target is None else list(target)
    taken, used = [], set()
    for row in order:
        label = int(y[row])
        if group[row] in used or (remaining is not None and remaining[label] == 0):
            continue
        taken.append(row)
        used.add(group[row])
        if remaining is not None:
            remaining[label] -= 1
        if len(taken) == 128:
            break
    assert len(taken) == len(used) == 128
    if remaining is not None:
        assert remaining == [0,0]
    return np.sort(taken)


def predict(model, matrix, y, supports, rows):
    result = []
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            batch = rows[start:start+8]
            support = supports[start:start+8]
            index = np.column_stack([support, batch]).T.copy()
            x = matrix[index].to("mps")
            label = torch.tensor(y[support.T.copy()],dtype=torch.float32,device="mps")
            logits = model((None, x, label), single_eval_pos=128)[:, :, :2]
            assert logits.shape == (1,len(batch),2)
            result.append(torch.softmax(logits[0] / .8, dim=1)[:,1].cpu().numpy())
    return np.concatenate(result).astype(float)


def design(tag, ids, y, parent):
    x, truth, roster, train, q, _, regional, route, source = geometry.inputs(tag)
    for a, b in ((truth,y),(roster,ids)):
        np.testing.assert_array_equal(a,b)
    geometry.geometry(tag)
    with np.load(geometry.OUT/f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["q"], q)
        assert z["source_hash"].item() == source
        coordinates = z["coords"]
    pos = np.flatnonzero(np.abs(parent[q]-.5) <= .1)
    ask = q[pos]
    group = np.array([p[:4] for p in ids])
    assert not np.isin(group[train],group[q]).any()
    close, uniform = [], []
    for i in pos:
        c = route[i]
        pool = regional[c]
        index = np.searchsorted(train,pool)
        np.testing.assert_array_equal(train[index],pool)
        distances = np.sum((coordinates[index]-coordinates[len(train)+i])**2,axis=1)
        local = draw(pool[np.argsort(distances,kind="stable")],group,y)
        matched = draw(np.random.default_rng(441+c).permutation(pool), group, y,
                       np.bincount(y[local],minlength=2))
        np.testing.assert_array_equal(np.bincount(y[local],minlength=2),np.bincount(y[matched],minlength=2))
        close.append(local)
        uniform.append(matched)
    close, uniform = np.stack(close), np.stack(uniform)
    return x, train, q, pos, ask, close, uniform, source


def forecast(tag, ids, y, parent):
    x, train, q, pos, ask, close, uniform, source = design(tag, ids, y, parent)
    path = OUT/f"{tag}.npz"
    if not path.is_file():
        model, config = model_v1()
        matrix = features(x, train, config)
        scores = [predict(model,matrix,y,s,ask) for s in (uniform,close)]
        idx = np.linspace(len(ask)-1,0,min(7,len(ask)),dtype=int)
        check = np.array([predict(model,matrix,y,close[i:i+1],ask[i:i+1])[0] for i in idx])
        np.testing.assert_allclose(check,scores[1][idx],rtol=2e-4,atol=3e-5)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[ask], ask=ask, q=q, train=ids[train], uniform=uniform,
                            close=close, y_close=y[close], y_uniform=y[uniform], source=source,
                            repeat_error=float(np.max(np.abs(check-scores[1][idx]))), p=scores)
        tmp.replace(path)
        del model
        torch.mps.empty_cache()
    with np.load(path) as z:
        for key, v in (("ids",ids[ask]),("q",q),("ask",ask),("train",ids[train]),("uniform",uniform),
                       ("close",close),("y_close",y[close]),("y_uniform",y[uniform]),("source",source)):
            np.testing.assert_array_equal(z[key],v)
        p = z["p"]
        assert p.shape == (2,len(ask)) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    null, real = np.full((2,len(q)),.5)
    null[pos], real[pos] = p
    return q, pos, null, real


def evaluate(forecaster, reports, method, version):
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.4)
    ids, y, champ, known, late = load_crossed_region()
    oof = np.full((3,len(y)),np.nan)
    eligible_rows = np.zeros(len(y),bool)
    report = dict(reference=59326492,folds={},
                  method=method,
                  gate="Stop when neither the native contrast nor its transfer improves on the first two folds. On five folds require both positive and either nonnegative late accuracy or three positive fold deltas.")
    for k in (4,0,1,2,3,"full"):
        tag = "full" if k=="full" else f"fold{k}"
        q, pos, null, real = forecaster(tag,ids,y,champ)
        score = replay(champ[q],null,real,.25,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],null,real,score,report,version=version,weight=.25)
            return
        oof[:,q]=[null,real,score]
        eligible_rows[q[pos]]=True
        obs=np.isfinite(oof[2])
        report["folds"][k]=dict(rows_tested=len(pos),delta=comparison(y[q],champ[q],score))
        report["native"]=comparison(y[eligible_rows],oof[0,eligible_rows],oof[1,eligible_rows])
        report["all"]=comparison(y[obs],champ[:len(y)][obs],oof[2,obs])
        report["later"]=comparison(y[late],champ[:len(y)][late],oof[2,late])
        gains=[report[key]["net"] for key in ("native","all")]
        stop=k==0 and max(gains)<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            positive=sum(f["delta"]["net"]>0 for f in report["folds"].values())
            stop=min(gains)<=0 or (report["later"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (reports/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,len(pos),gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    with threadpool_limits(1):
        evaluate(forecast,REPORT,
                 "Built with original 2022 TabPFN. For reference probabilities between 0.40 and 0.60, use the nearest passenger from each of 128 distinct training bookings within that person's frozen TabICL regional support. Match a uniformly ordered control from that same regional pool to both label counts with exactly 128 distinct bookings. Use the same original network, feature order, training-only normalization and temperature for both contexts. Add one quarter of the log odds contrast to the scored parent.",
                 "rank_first_tabpfnv1_individual_context")
