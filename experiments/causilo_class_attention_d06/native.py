"""Perturb positive-key odds at only the final native Causilo query attention."""

from pathlib import Path
from unittest.mock import patch
import gc
import json
import math
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from experiments.causilo_banked_attention_d06.native import CausiloClassifier, RELEASE, WEIGHT, FEE, rows
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/causilo_class_attention_d06"
REPORT = ROOT / "reports" / OUT.name
LAMBDA = math.log(3)


def calibration(ids, t, s):
    g = ids.astype("U4")
    allowed = t[~np.isin(g[t], g[s])]
    rng = np.random.default_rng(60419)
    perm = rng.permutation(allowed)
    _, first = np.unique(g[perm], return_index=True)
    return np.sort(rng.permutation(perm[first])[:1024])


def score(layer, query, context, groups):
    a = layer.attention
    scaled = a.scaling(query, context.key.shape[-2])
    affinity = (scaled @ context.key.transpose(-1, -2)) / math.sqrt(scaled.shape[-1])
    probability = affinity.softmax(-1)
    outputs = []
    for group in groups:
        mask = torch.as_tensor(group, device=scaled.device)
        positive = probability[..., mask] @ context.value[..., mask, :]
        negative = probability[..., ~mask] @ context.value[..., ~mask, :]
        mass = probability[..., mask].sum(-1, keepdim=True)
        for ratio in (3.0, 1/3):
            combined = (ratio*positive + negative) / (1+(ratio-1)*mass)
            rows = combined.transpose(-3,-2).contiguous().view(*query.shape[:-3],query.shape[-2],a.width)
            outputs.append(a.output(rows))
    return outputs


def logits_for(model, x, q, masks):
    engine = model._engine
    layer = engine.model.prediction.layers[-1]
    head = engine.model.prediction.head
    order = list(map(int,engine.state.dataset.ensemble.class_permutations[0][:2]))
    original_attend, original_finish = layer.attention.attend, layer._finish
    pending = []
    batches = []

    def attend(query, context, weights=None, **kwargs):
        assert not pending and weights is None
        pending.extend(score(layer,query,context,masks))
        return original_attend(query,context,weights,**kwargs)

    def finish(rows, update):
        assert len(pending) == 4
        outputs = []
        for value in (update, *pending):
            raw = head(original_finish(rows,value))
            outputs.append((raw[...,order[1]] - raw[...,order[0]]).flatten().cpu().numpy())
        pending.clear()
        batches.append(np.stack(outputs))
        return original_finish(rows,update)

    with patch.object(layer.attention,"attend",attend), patch.object(layer,"_finish",finish):
        p = np.concatenate([model.predict_proba(x.iloc[q[i:i+64]])[:,1] for i in range(0,len(q),64)])
    z = np.concatenate(batches, axis=1)
    dense = torch.from_numpy(z[0]).sigmoid().numpy()
    assert z.shape == (5,len(q)) and np.isfinite(z).all() and not pending
    error = np.max(abs(dense-p)).item()
    assert error < 5e-6, error
    return z, error


def audited_public(model,x,q,mask,factor):
    a = model._engine.model.prediction.layers[-1].attention

    def attend(query,context,weights=None,**kwargs):
        assert weights is None
        scaled = a.scaling(query,context.key.shape[-2])
        bias = torch.as_tensor(mask,device=query.device,dtype=query.dtype)*factor
        result = F.scaled_dot_product_attention(scaled,context.key,context.value,attn_mask=bias.view(1,1,1,-1))
        rows = result.transpose(-3,-2).contiguous().view(*query.shape[:-3],query.shape[-2],a.width)
        return a.output(rows)

    with patch.object(a,"attend",attend):
        return model.predict_proba(x.iloc[q])[:,1]


def run(tag,x,ids,y):
    s,q,source = rows(tag,ids,y)
    t,_ = get_rows("fold4" if tag=="probe" else tag)
    cal = calibration(ids,t,s)
    if tag=="probe":
        cal=cal[:30]
    ask=np.r_[cal,q]
    g=ids.astype("U4")
    assert len(np.unique(g[cal]))==len(cal) and not np.isin(g[q],g[np.r_[s,cal]]).any()
    dig=sha256(REPORT/"protocol.json")
    path=OUT/f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for key,v in (("s",s),("q",q),("cal",cal),("ids",ids[ask]),("labels",y[s]),("source",source),("protocol",dig)):
                np.testing.assert_array_equal(z[key],v)
        return
    paid=(x[FEE].iloc[s].to_numpy(float)>0).any(1)
    solo=x.BookingSize.iloc[s].to_numpy()==1
    groups=paid.astype(int)*2+solo.astype(int)
    actual=y[s].astype(bool)
    sham=actual.copy()
    rng=np.random.default_rng(61552)
    for i in np.unique(groups):
        m=groups==i
        sham[m]=rng.permutation(sham[m])
        assert sham[m].sum()==actual[m].sum()
    model=CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",device="cpu", n_estimators=1,
                            max_context=2048,use_kv_cache=True,random_state=441)
    model.fit(x.iloc[s],y[s])
    np.testing.assert_array_equal(model._engine.state.dataset.targets,y[s])
    z, dense_error = logits_for(model,x,ask,(actual,sham))
    indices=np.linspace(len(ask)-1,0,min(24,len(ask)),dtype=int)
    errors=[]
    for j,(mask,v) in enumerate(((np.ones(len(s),bool),LAMBDA),(actual,LAMBDA),(actual,-LAMBDA),
                                 (sham,LAMBDA),(sham,-LAMBDA))):
        p=audited_public(model,x,ask[indices],mask,v)
        err=np.max(abs(p-torch.from_numpy(z[j,indices]).sigmoid().numpy())).item()
        assert err < 2e-5, err
        errors.append(err)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,s=s,q=q,cal=cal,ids=ids[ask],labels=y[s],support=ids[s],logits=z,sham=sham,
                        source=source,protocol=dig)
    tmp.replace(path)
    payload={"sha256":sha256(path),"support_rows":len(s),"calibration_rows":len(cal),"held_rows":len(q),
             "dense_error":dense_error,"public_attention_errors":errors,"shuffled_label_changes":int((actual!=sham).sum()),
             "mean_abs_true_logit_response":np.abs((z[1]-z[2])*.5).mean().item(),
             "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (REPORT/f"{tag}_native.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(tag,payload,flush=True)
    del model
    gc.collect()


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert sha256(RELEASE/"model.safetensors")==WEIGHT
    x,y,_,ids=load_manifest()
    with torch.inference_mode():
        for tag in sys.argv[1:]:
            run(tag,x,ids,y)
