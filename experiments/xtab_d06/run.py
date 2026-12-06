"""Paired XTab transfer pilot on a fixed booking-disjoint sample. Run from repo root."""
import os

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import hashlib
import json
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prepare import OUT, REPORT, ROOT, prepare

prepare()
sys.path[:0] = [str(OUT), str(ROOT)]
from author_xtab.ft_transformer import CLSToken, FT_Transformer
from author_xtab.utils import init_weights
from experiments.lightpfn_d02.run import load_manifest

SEED = 60412


def encode(frame, fit):
    numeric = list(frame.select_dtypes("number").columns)
    categorical = [name for name in frame.columns if name not in numeric]
    numbers = frame[numeric].to_numpy(dtype=np.float32)
    center = np.nanmean(numbers[fit], axis=0)
    scale = np.nanstd(numbers[fit], axis=0)
    numbers = np.clip((numbers - center) / np.where(scale > 0, scale, 1), -8, 8)
    cats, sizes = [], []
    for name in categorical:
        col = frame[name]
        vocab = {v: i + 2 for i, v in enumerate(sorted(col.iloc[fit].dropna().unique()))}
        mapped = col.map(vocab).fillna(1).astype(int)
        cats.append(mapped.mask(col.isna(), 0).to_numpy())
        sizes.append(2 + len(vocab))
    return (torch.tensor(numbers), torch.tensor(np.stack(cats, axis=1))), sizes


class TableClassifier(nn.Module):
    def __init__(self, n_numeric, sizes, release):
        super().__init__()
        width = 192
        self.slopes = nn.Parameter(torch.empty(n_numeric, width))
        self.intercepts = nn.Parameter(torch.empty(n_numeric, width))
        self.missing = nn.Parameter(torch.empty(n_numeric, width))
        for parameter in (self.slopes, self.intercepts, self.missing):
            nn.init.uniform_(parameter, -width ** -0.5, width ** -0.5)
        self.categories = nn.ModuleList(nn.Embedding(size, width) for size in sizes)
        self.categories.apply(init_weights)
        self.cls = CLSToken(d_token=width, initialization="uniform")
        self.backbone = FT_Transformer(
            d_token=width, n_blocks=3, attention_n_heads=8, attention_dropout=0.2,
            attention_initialization="kaiming", attention_normalization="layer_norm",
            ffn_d_hidden=192, ffn_dropout=0.1, ffn_activation="geglu", ffn_normalization="layer_norm",
            residual_dropout=0., prenormalization=True, first_prenormalization=False,
            last_layer_query_idx=None, n_tokens=None, kv_compression_ratio=None, kv_compression_sharing=None,
            head_activation="relu", head_normalization="layer_norm", d_out=width, projection=False,
        )
        self.head = FT_Transformer.Head(d_in=width, d_out=2, bias=True, activation="relu", normalization="layer_norm")
        self.head.apply(init_weights)
        self.backbone.load_state_dict(release, strict=True)

    def forward(self, numbers, cats):
        affine = self.intercepts + torch.nan_to_num(numbers)[:, :, None] * self.slopes
        num_tokens = torch.where(torch.isnan(numbers)[:, :, None], self.missing, affine)
        cat_tokens = torch.stack([feature(cats[:, i]) for i, feature in enumerate(self.categories)], dim=1)
        tokens = self.cls(torch.cat([num_tokens, cat_tokens], dim=1))
        return self.head(self.backbone(tokens))


def fit_predict(release, data, categories, s, labels, q):
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    model = TableClassifier(data[0].shape[1], categories, release)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    target = torch.as_tensor(labels, dtype=torch.long)
    s_tensor = torch.tensor(s)
    for epoch in range(3):
        for batch in torch.randperm(len(s), generator=order).split(32):
            rows = s_tensor[batch]
            loss = nn.functional.cross_entropy(model(data[0][rows], data[1][rows]), target[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()

    @torch.inference_mode()
    def predict(rows, chunks):
        return torch.cat([model(data[0][rows[i:i+chunks]], data[1][rows[i:i+chunks]]).softmax(-1)[:, 1]
                          for i in range(0, len(rows), chunks)]).numpy()

    p = predict(q, 32)
    reversed_p = predict(q[::-1].copy(), 17)[::-1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p, reversed_p, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(p >= 0.5, reversed_p >= 0.5)
    return p, float(np.max(np.abs(p-reversed_p)))


def metrics(y, p):
    p = np.clip(p.astype(float), 1e-9, 1-1e-9)
    return dict(correct=int(((p >= 0.5) == y).sum()), accuracy=float(((p >= 0.5) == y).mean()),
                brier=float(np.mean((p-y)**2)), log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))


def paired(y, candidate, reference):
    left, right = (candidate >= 0.5) == y, (reference >= 0.5) == y
    return dict(fixed=int((left & ~right).sum()), lost=int((right & ~left).sum()), net=int(left.sum()-right.sum()))


def run():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, groups, ids = load_manifest()
    rng = np.random.default_rng(SEED)
    source = ROOT / "artifacts/tabicl_cluster_context_d02/fold3_ordinary.npz"
    with np.load(ROOT / "artifacts/dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        reserved = design["reserved"][:len(y)]
    with np.load(source) as z:
        support, query = z["support"], z["ask"]
        np.testing.assert_array_equal(z["support_ids"], ids[support])
        np.testing.assert_array_equal(z["query_ids"], ids[query])
        np.testing.assert_array_equal(z["support_labels"], y[support])
        assert not np.intersect1d(groups[support], groups[query]).size
        assert not reserved[support].any()
        s = np.sort(rng.choice(support, 512, replace=False))
        eligible = query[query < len(y)]
        eligible = eligible[~reserved[eligible]]
        q = np.sort(rng.choice(eligible, 256, replace=False))
        tabicl = dict(zip(query, z["p"]))
    data, sizes = encode(x, s)
    p = {"tabicl": np.array([tabicl[i] for i in q])}
    releases, checks, timings = {}, {}, {}
    for name in ("iter_0", "iter_2k"):
        tick = perf_counter()
        releases[name] = torch.load(OUT / f"{name}.ckpt", map_location="cpu", weights_only=True)["state_dict"]
        p[name], checks[name] = fit_predict(releases[name], data, sizes, s, y[s], q)
        timings[name] = perf_counter()-tick
    assert releases["iter_0"].keys() == releases["iter_2k"].keys()
    changed = sum(int(torch.count_nonzero(v != releases["iter_0"][k])) for k, v in releases["iter_2k"].items())
    assert changed > 0
    total = sum(v.numel() for v in releases["iter_2k"].values())
    for name in ("iter_0", "iter_2k"):
        p[name+"_mix20"] = 0.8*p["tabicl"] + 0.2*p[name]
    result = dict(protocol_sha256=hashlib.sha256((REPORT/"protocol.json").read_bytes()).hexdigest(),
                  data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  support_rows=len(s), query_rows=len(q), support_bookings=len(np.unique(groups[s])),
                  query_bookings=len(np.unique(groups[q])), columns=list(x.columns),
                  label_positive=int(y[q].sum()), support_positive=int(y[s].sum()),
                  backbone_tensors=len(releases["iter_0"]), backbone_parameters=total,
                  different_pretrained_parameters=changed, cpu_threads=torch.get_num_threads(),
                  metrics={name:metrics(y[q], values) for name,values in p.items()},
                  paired={"2k_vs_0":paired(y[q],p["iter_2k"],p["iter_0"]),
                          "2k_vs_tabicl":paired(y[q],p["iter_2k"],p["tabicl"]),
                          "2k_mix20_vs_tabicl":paired(y[q],p["iter_2k_mix20"],p["tabicl"]),
                          "0_mix20_vs_tabicl":paired(y[q],p["iter_0_mix20"],p["tabicl"])},
                  seconds_by_model=timings, reorder_max_abs=checks, torch=str(torch.__version__),
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform == "darwin" else 1024),
                  elapsed_seconds=perf_counter()-start)
    np.savez_compressed(OUT/"pilot.npz", support=s, support_ids=ids[s], query=q, query_ids=ids[q],
                        outcomes=y[q], **p)
    (REPORT/"pilot.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
