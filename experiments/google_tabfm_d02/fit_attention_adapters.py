"""Learn rank-four updates to TabFM's final attention Q and V on early-booking episodes."""
import json
import time
import sys

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import DESIGN, ROOT, WEIGHTS, TabFMClassifier, group_sample, load_manifest, load_model


class LowRankProjection(nn.Module):
    def __init__(self, original, rank=4):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, original.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.down.to(original.weight.device)
        self.up.to(original.weight.device)

    def forward(self, x):
        return self.original(x) + self.up(self.down(x.float())).to(x.dtype)


def extract(model, x, y, g, t, q, capture=True):
    assert not np.isin(g[t], g[q]).any()
    estimator = TabFMClassifier(model=model, n_estimators=4, random_state=441, batch_size=1)
    estimator.fit(x.iloc[t], y[t])
    hidden = []

    def stash(_, args):
        hidden.append(args[0][0, :len(t)+len(q)].detach().to("cpu"))

    layer = model.icl_predictor.tf_icl.blocks[-1]
    hook = layer.register_forward_pre_hook(stash) if capture else None
    try:
        native = estimator.predict_proba(x.iloc[q])[:, 1]
    finally:
        if hook is not None:
            hook.remove()
    signs = [1. if offset == 0 else -1. for offsets in estimator.ensemble_generator_.class_shift_offsets_.values()
             for offset in offsets]
    assert len(signs) == 4 and estimator.average_logits and not estimator.enable_nnls
    if capture:
        assert all(h.shape == (len(t)+len(q), 1024) for h in hidden) and len(hidden) == 4
    return {"features":hidden, "support":len(t), "signs":signs, "temperature":estimator.softmax_temperature,
            "query_rows":q, "native":native}


def logits_from_block(model, episode, rows):
    scores = []
    stage = model.icl_predictor
    for feature, sign in zip(episode["features"], episode["signs"],strict=True):
        cut = episode["support"]
        support = feature[:cut][None].to("mps")
        query = feature[cut:][rows][None].to("mps")
        state = stage.tf_icl.blocks[-1](query, support, support)
        classes = stage.decoder(stage.ln(state)).float()[0, :, :2]
        scores.append(sign * (classes[:, 1] - classes[:, 0]))
    return torch.stack(scores).mean(0) / episode["temperature"]


def compare(new, old, target):
    true = (new >= .5) == target
    previous = (old >= .5) == target
    return dict(rows=len(target), correct=int(true.sum()), fixed=int((true & ~previous).sum()),
                harmed=int((~true & previous).sum()), log_loss=float(-np.log(np.where(target,new,1-new).clip(1e-8)).mean()))


def run():
    start = time.monotonic()
    torch.manual_seed(10027)
    torch.set_num_threads(2)
    model = load_model().to("mps").requires_grad_(False)
    attention = model.icl_predictor.tf_icl.blocks[-1].attn
    x, y, group, ids = load_manifest()
    n = len(y)
    for col in x.select_dtypes(include=["string","category","object"]):
        x[col] = x[col].astype(object).where(x[col].notna(),np.nan)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(group, z["group"])
        np.testing.assert_array_equal(y, z["y"])
        fold, reserve = z["folds"][0,:n], z["reserved"][:n]
    early = np.flatnonzero(~reserve)
    with np.load(ROOT/"artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(y,z["y"])
        late = np.flatnonzero(z["later"])
        prior = z["parent"][late]
    assert not np.isin(group[early],group[late]).any()
    with np.load(ROOT/"artifacts/causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        champion_logit = logit(z["causilo_full"][late].astype(float).clip(1e-8,1-1e-8)) + np.where(prior,np.log(2),-np.log(2))
    with np.load(WEIGHTS/"mps_members4_context7659_query1033.npz") as z:
        np.testing.assert_array_equal(ids[early],z["context_ids"])
        np.testing.assert_array_equal(ids[late],z["ids"])
        frozen = z["prediction"]
    # Verify the unmodified module against the zero-initialized adapter on identical inputs.
    smoke_t = group_sample(np.flatnonzero(~reserve & (fold!=0)),group,128,215)
    smoke_q = group_sample(np.flatnonzero(~reserve & (fold==0)),group,48,313)
    smoke = extract(model,x,y,group,smoke_t,smoke_q)
    attention.q_proj = LowRankProjection(attention.q_proj)
    attention.v_proj = LowRankProjection(attention.v_proj)
    unchanged = extract(model,x,y,group,smoke_t,smoke_q,capture=False)["native"]
    initial_error = float(np.max(np.abs(smoke["native"] - unchanged)))
    np.testing.assert_array_equal(smoke["native"], unchanged)
    truth = torch.as_tensor(y[smoke_q],device="mps",dtype=torch.float32)
    replay = logits_from_block(model,smoke,np.arange(len(smoke_q)))
    initial_replay_error = float(np.max(np.abs(expit(replay.detach().cpu().numpy()) - unchanged)))
    assert initial_replay_error < .035
    F.binary_cross_entropy_with_logits(replay,truth).backward()
    grads = {name:float(layer.up.weight.grad.norm().detach().cpu()) for name,layer in
             [("last_query",attention.q_proj),("last_value",attention.v_proj)]}
    assert min(grads.values()) > 0 and np.isfinite(list(grads.values())).all()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 16384
    print("zero and gradient",initial_error,initial_replay_error,grads,flush=True)
    episodes = []
    for i in range(4):
        context = group_sample(np.flatnonzero(~reserve & (fold != i)),group,1536,6501+i)
        q = np.flatnonzero(~reserve & (fold == i))
        assert not np.isin(group[late],group[np.r_[context,q]]).any()
        episodes.append(extract(model,x,y,group,context,q))
        print("early episode",i,len(q),flush=True)
    order = np.concatenate([e["query_rows"] for e in episodes])
    np.testing.assert_array_equal(np.sort(order),early)
    optimizer = torch.optim.AdamW(trainable, lr=.0004, weight_decay=.02)
    generator = np.random.default_rng(77012)
    updates = [(i,a) for i,e in enumerate(episodes)
               for a in np.array_split(generator.permutation(len(e["query_rows"])), (len(e["query_rows"])+127)//128)]
    for seq in generator.permutation(len(updates)):
        i, rows = updates[seq]
        e = episodes[i]
        optimizer.zero_grad(set_to_none=True)
        values = logits_from_block(model,e,rows)
        target = torch.as_tensor(y[e["query_rows"][rows]],device="mps",dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(values,target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.)
        optimizer.step()
    movement = {"query_up":float(attention.q_proj.up.weight.norm().detach().cpu()),
                "value_up":float(attention.v_proj.up.weight.norm().detach().cpu())}
    assert min(movement.values()) > 0
    del episodes
    torch.mps.empty_cache()
    # End-to-end official four-member inference; no cached-replay approximation enters evaluation.
    adapted = extract(model,x,y,group,early,late,capture=False)["native"]
    p = expit(champion_logit)
    def combine(score):
        return expit((champion_logit+logit(score.astype(float).clip(1e-8,1-1e-8)))/2)
    rows = {"frozen":frozen,"adapted":adapted,"public_59254610":p,"equal_frozen":combine(frozen),"equal_adapted":combine(adapted)}
    measures = {k:{"versus_frozen":compare(a,frozen,y[late]),"versus_public":compare(a,p,y[late]),
                   "versus_frozen_equal_blend":compare(a,rows["equal_frozen"],y[late])} for k,a in rows.items()}
    report = {"model":"Google TabFM 1.1 BF16, four members, seed 441", "parameter_count":16384, "rank":4,
              "learning_rate":.0004, "epochs":1,"updates":len(updates),"all_early_query_rows":len(early),"episode_support_rows":1536,
              "held_rows":len(late),"initial_native_max_error":initial_error,"smoke_replay_error":initial_replay_error,
              "gradients":grads,"movement":movement,"results":measures,"runtime_s":time.monotonic()-start,
              "design":"Frozen first 23 ICL blocks. The last attention query and value projections receive shared trainable rank-4 updates. "
                       "Labels of earlier episodic query bookings train only those updates. Every support/query split excludes entire bookings "
                       "and the held cohort never enters optimization. Evaluation uses full unshortened native model inference with all early support."}
    (ROOT/"reports/google_tabfm_1_1_d02/last_attention_adapters.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(WEIGHTS/"later_last_attention_adapters.npz",ids=ids[late],**rows)
    print(measures,flush=True)


def compare_latest():
    sys.path.insert(0, str(ROOT))
    from scored_context_incumbent import load
    ids, y, champ, _, late = load()
    index = np.flatnonzero(late)
    with np.load(WEIGHTS / "later_last_attention_adapters.npz") as z:
        np.testing.assert_array_equal(ids[index], z["ids"])
        frozen, adapted = z["frozen"], z["adapted"]
    y = y[index]
    champ = champ[index]
    def equal(p):
        return expit((logit(champ.clip(1e-8, 1-1e-8)) + logit(p.astype(float).clip(1e-8,1-1e-8)))/2)
    baseline = equal(frozen)
    probabilities = {"champion":champ,"frozen":frozen,"adapted":adapted,"equal_frozen":baseline,"equal_adapted":equal(adapted)}
    results = {k:{"versus_59257434":compare(p,champ,y),"versus_unadapted_equal":compare(p,baseline,y)}
               for k,p in probabilities.items()}
    target = ROOT/"reports/google_tabfm_1_1_d02/last_attention_adapters.json"
    report = json.loads(target.read_text())
    report["new_champion_comparison"] = results
    report["different_frozen_adapted"] = dict(classes=int(((frozen>=.5)!=(adapted>=.5)).sum()),
        mean_probability=float(np.abs(adapted-frozen).mean()), maximum_probability=float(np.abs(adapted-frozen).max()))
    target.write_text(json.dumps(report,indent=2)+"\n")
    print(results,flush=True)


if __name__ == "__main__":
    if "--compare-latest" not in sys.argv:
        run()
    compare_latest()
