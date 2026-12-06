"""Class-index symmetrization with the original TabSil standard member and matched control."""
from unittest.mock import patch
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import gc
import hashlib
import json
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.replicated_exclusion_d05.run import states
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/tabsil_class_order_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
TOL = 3e-5


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def predict(model, frame, rows):
    p = model.predict_proba(frame.iloc[rows].reset_index(drop=True)).astype(float)
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
    assert np.all((p >= 0) & (p <= 1))
    return p[:, 1]


def run(tag, x, y, ids, model):
    import torch
    probe = tag == "probe"
    fold = "fold4" if probe else tag
    _, q, s = author.rows("tabsil", fold, ids, y)
    archived = author.load("tabsil", fold, ids, y)
    if probe:
        sel = np.linspace(0, len(q)-1, 48, dtype=int)
        q, archived = q[sel], archived[sel]
    source = author.OUT / f"tabsil_{fold}.npz"
    out = OUT / f"{tag}.npz"
    if out.exists():
        with np.load(out) as z:
            for key, value in [("q", q), ("s", s), ("ids", ids[q]), ("labels", y[s]),
                               ("protocol", sha256(PROTOCOL)), ("source", sha256(source))]:
                np.testing.assert_array_equal(z[key], value)
            np.testing.assert_allclose(z["p"][0], archived, rtol=0, atol=TOL)
            assert np.isfinite(z["p"]).all() and z["p"].shape == (2, len(q))
            return q, z["p"], json.loads(z["checks"].item())
    start = time.monotonic()
    orig, = model._default_members(np.random.default_rng(441), 2)
    assert orig.kind == "standard" and orig.seed == 440371281
    np.testing.assert_array_equal(orig.class_permutation, [1, 0])
    inputs = x.iloc[s].reset_index(drop=True)
    queries = x.iloc[q].reset_index(drop=True)
    if probe:
        model.fit(inputs, y[s])
        public = predict(model, x, q)
        np.testing.assert_allclose(public, archived, atol=TOL, rtol=0)
        model.contexts_ = None
        gc.collect()
    p = []
    checks = {"permutations": [[1, 0], [0, 1]], "kind": orig.kind, "seed": orig.seed,
              "support": len(s), "queries": len(q), "support_ids_sha256": digest(ids[s])}
    for i, member in enumerate([orig, replace(orig, class_permutation=1-orig.class_permutation)]):
        train_view = {}
        build = model._fit_contexts

        def capture(y_trains):
            data = model.X_trains_[0]
            train_view["train_matrix_sha256"] = digest(data)
            train_view["training_matrix_shape"] = list(data.shape)
            return build(y_trains)

        with patch.object(model, "_fit_contexts", capture):
            model.fit_members(inputs, model._fit_labels(y[s]), [member])
        np.testing.assert_array_equal(model.classes_, [0, 1])
        np.testing.assert_array_equal(model.y_trains_[0], member.class_permutation[y[s]])
        prep = model.preprocessors_[0]
        start_member, stop_member, ctx = model.contexts_[0]
        assert (start_member, stop_member, ctx.n_train) == (0, 1, len(s))
        np.testing.assert_array_equal(ctx.labels[0].argmax(-1).cpu().numpy(), member.class_permutation[y[s]])
        evidence = {**train_view,
                    "query_matrix_sha256": digest(model._test_inputs(queries)(0)),
                    "feature_order": prep.order.tolist(),
                    "query_matrix_shape": list(model._test_inputs(queries)(0).shape)}
        if i == 0:
            checks["preprocessing"] = evidence
            checks["original_decoder_keys_sha256"] = digest(ctx.decoder_keys.cpu().numpy())
        else:
            assert checks["preprocessing"] == evidence
            checks["other_decoder_keys_sha256"] = digest(ctx.decoder_keys.cpu().numpy())
        pr = np.concatenate([predict(model, x, q[j:j+128]) for j in range(0,len(q),128)])
        if probe:
            checks["noop_max_abs_public_error"] = float(abs(pr-public).max()) if i == 0 else checks["noop_max_abs_public_error"]
            with closing(model._iter_logits(queries, model.y_trains_)) as batches:
                index, scores = next(batches)
                assert index == 0
                raw = scores[:, :2][:, member.class_permutation]
                raw = torch.softmax(raw / model.softmax_temperature, dim=-1)[:, 1].cpu().numpy()
            delta = float(abs(raw-pr).max())
            checks.setdefault("inverse_mapping_max_abs_errors",[]).append(delta)
            assert delta < TOL and checks["noop_max_abs_public_error"] < TOL
        if i == 0:
            error = float(abs(pr-archived).max())
            assert error < TOL
            checks["original_max_abs_archive_error"] = error
        p.append(pr)
        del ctx
        model.contexts_ = None
        gc.collect()
    checks["elapsed_seconds"] = time.monotonic()-start
    checks["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    checks["paired_max_abs_difference"] = float(abs(p[0]-p[1]).max())
    with out.with_suffix(".tmp.npz").open("wb") as f:
        np.savez_compressed(f, q=q, s=s, ids=ids[q], labels=y[s], p=p, protocol=sha256(PROTOCOL),
                            source=sha256(source), checks=json.dumps(checks))
    out.with_suffix(".tmp.npz").replace(out)
    print(tag, "max difference", checks["paired_max_abs_difference"], flush=True)
    return q, np.stack(p), checks


def make_predictions(tag, frame, anchor, state):
    q, scores, _ = frame
    original, swapped = scores
    avg = scores.mean(0)
    odds = lambda v: logit(np.clip(v, 1e-7, 1-1e-7))
    change = odds(avg)-odds(original)
    cut = np.quantile(original, np.arange(1, 10)/10)
    cells = pd.DataFrame(dict(physical=state[q], tier=np.searchsorted(cut,original)))
    order = np.arange(len(q))
    rng = np.random.default_rng(42016 + (4 if tag == "probe" else int(tag[4:])))
    for group in cells.groupby(["physical","tier"],sort=True).indices.values():
        if len(group) > 1:
            seq = rng.permutation(group)
            order[seq] = np.roll(seq, 1)
    assert np.array_equal(np.sort(order), np.arange(len(q)))
    np.testing.assert_array_equal(cells.to_numpy(), cells.iloc[order].to_numpy())
    sham = expit(odds(original) + change[order])
    primary = replay(anchor[q], original, avg, .25, 1e-7)
    control = expit(odds(anchor[q]) + .25*change[order])
    return np.stack([q, original, swapped, avg, sham, anchor[q], primary, control, order!=np.arange(len(q))])


def summarize(data, y):
    q, original, swapped, avg, sham, anchor, primary, control, moved = data
    q = q.astype(int)
    assert len(np.unique(q)) == len(q)
    diff = swapped - original
    return dict(rows=len(q), signed_mean_swapped_minus_original=float(diff.mean()),
                mean_abs_order_difference=float(abs(diff).mean()), max_abs_order_difference=float(abs(diff).max()),
                order_abs_quantiles=np.quantile(abs(diff), [.5,.9,.99]).tolist(),
                opposite_order_calls=int(((original >= .5)!=(swapped >= .5)).sum()), control_moved=int(moved.sum()),
                native_swapped=comparison(y[q],original,swapped), native=comparison(y[q],original,avg),
                native_control=comparison(y[q],original,sham), transfer=comparison(y[q],anchor,primary),
                transfer_control=comparison(y[q],anchor,control))


def gate(metrics,late):
    n=metrics["native"]
    return bool(metrics["transfer"]["net"] > max(0,metrics["transfer_control"]["net"])
                and late["transfer"]["net"]>=0
                and (n["net"]>0 or n["after_log_loss"]<n["before_log_loss"]))


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,y,_,ids=load_manifest()
    known_ids,known_y,members,known,late=load_members()
    np.testing.assert_array_equal(ids,known_ids)
    np.testing.assert_array_equal(y,known_y)
    for c in author.CATEGORIES:
        x[c]=pd.Categorical(x[c])
    state=states(ids)
    anchor=members.mean(0)
    spec=json.loads(author.PROTOCOL.read_text())["sources"]["tabsil"]
    model=author.make("tabsil",OUT,spec)
    model.model.inference_chunk_cells=32768
    result={"protocol":sha256(PROTOCOL), "author_model":spec, "parents":MEMBERS, "checks":{}, "folds":{}}
    probe=run("probe",x,y,ids,model)
    result["checks"]["probe"]=probe[2]
    result["probe"]=summarize(make_predictions("probe",probe,anchor,state),y)
    result["asymmetry_observed"] = probe[2]["paired_max_abs_difference"] > TOL
    if result["asymmetry_observed"]:
        data=[]
        for tags,name in [(("fold4","fold0"),"screen"),(("fold1","fold2","fold3"),"full")]:
            for tag in tags:
                f=run(tag,x,y,ids,model)
                result["checks"][tag]=f[2]
                result["checks"][tag]["packet_sha256"]=sha256(OUT/f"{tag}.npz")
                assert known[f[0]].all() and np.all(late[f[0]]==(tag=="fold4"))
                d=make_predictions(tag,f,anchor,state)
                result["folds"][tag]=summarize(d,y)
                data.append(d)
            joined=np.column_stack(data)
            exclude=~np.isin(joined[0].astype(int),probe[0])
            result[name]={"overall":summarize(joined,y),"excluding_probe":summarize(joined[:,exclude],y)}
            result[name]["passed"]=gate(result[name]["overall"],result["folds"]["fold4"])
            if not result[name]["passed"]:
                break
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
