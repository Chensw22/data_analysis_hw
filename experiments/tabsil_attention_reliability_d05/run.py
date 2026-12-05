"""Learn how concentration of native TabSil attention on bookings affects head reliability."""

from pathlib import Path
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.replicated_exclusion_d05.run import states
from experiments.receipt_index_directions_d05.run import odds
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "tabsil_attention_reliability_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("concentration",)


def plan(tag, ids, y):
    t, q, s = author.rows("tabsil", tag, ids, y)
    g = ids.astype("U4")
    c = t[~np.isin(g[t], g[s])]
    groups = np.unique(g[c])
    split = np.random.default_rng(40511).permutation(groups)[: len(groups) // 2]
    assert not np.isin(g[c], g[np.r_[q, s]]).any()
    return t, q, s, c, np.isin(g[c], split)


def probability(raw):
    pos = np.maximum(raw, 1e-5) + 3e-5
    neg = np.maximum(1 - raw, 1e-5) + 3e-5
    return pos / (pos + neg)


def native(estimator, frame, query, s, g, y):
    import torch
    from tabsil.models.column_row_transformer import _scale_query

    start, stop, context = estimator.contexts_[0]
    decoder = estimator.model.heads["classification"]
    assert (start, stop, context.n_train, estimator.softmax_temperature) == (0, 1, len(s), 1.0)
    orig = estimator.preprocessors_[0].member.class_permutation
    np.testing.assert_array_equal(context.labels[0].argmax(-1).numpy(), orig[y[s]])
    group = np.unique(g[s], return_inverse=True)[1]
    ng = int(group.max()) + 1
    captured = []

    def capture(_module, _args, projection):
        z = projection.view(1, -1, decoder.heads, decoder.head_dim).transpose(1, 2)
        z = _scale_query(decoder, z, len(s))
        a = torch.softmax((z @ context.decoder_keys.transpose(-1, -2)) / np.sqrt(decoder.head_dim), dim=-1)[0]
        h, r, n = a.shape
        pos = torch.as_tensor(y[s], dtype=a.dtype)
        p = (a @ pos).T
        index = torch.as_tensor(group).expand(h, r, n)

        def squares(weight):
            by_booking = torch.zeros((h, r, ng), dtype=a.dtype).scatter_add_(-1, index, weight)
            return by_booking.square().sum(-1).T

        def effective(mass, sumsq):
            return torch.log((mass.square() / sumsq.clamp_min(1e-25)).clamp_min(1))

        lpos = effective(p, squares(a * pos))
        lneg = effective(1 - p, squares(a * (1 - pos)))
        lt = effective(torch.ones_like(p), squares(a))
        captured.append(
            (p.numpy().copy(), torch.stack([lt, (lpos + lneg) / 2, lpos - lneg], -1).numpy().copy())
        )

    hook = decoder.q_projection.register_forward_hook(capture)
    prob = []
    try:
        for i in range(0, len(query), 128):
            prob.append(estimator.predict_proba(frame.iloc[query[i : i + 128]].reset_index(drop=True))[:, 1])
    finally:
        hook.remove()
    verify = np.concatenate(prob)
    heads = np.concatenate([v[0] for v in captured]).astype(float)
    features = np.concatenate([v[1] for v in captured]).astype(float)
    np.testing.assert_allclose(probability(heads.mean(1)), verify, rtol=0, atol=3e-5)
    assert heads.shape == (len(query), 6) and features.shape == (len(query), 6, 3)
    return heads, features, verify


def weights(h, f, y):
    nh = h.shape[1]
    dim = f.shape[-1]

    def value(b):
        w = softmax(b[:nh] + f @ b[nh:], axis=1)
        avg = (w * h).sum(1)
        p = probability(avg)
        dp = (p - y) * (
            (avg >= 1e-5) / (np.maximum(avg, 1e-5) + 3e-5)
            + ((1 - avg) >= 1e-5) / (np.maximum(1 - avg, 1e-5) + 3e-5)
        )
        grad = dp[:, None] * w * (h - avg[:, None])
        loss = -np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))
        return loss + 6 * b @ b, np.r_[grad.sum(0), np.einsum("ij,ijk->k", grad, f)] + 12 * b

    r = minimize(
        value, np.zeros(nh + dim), method="L-BFGS-B", jac=True, options={"ftol": 1e-13, "gtol": 1e-7}
    )
    assert r.success, r.message
    return r.x


def calibrate(heads, features, truth, selected, ask, st):
    h, v = heads[selected], features[selected]
    m = v.mean(axis=(0, 1))
    sd = v.std(axis=(0, 1)).clip(0.03)
    f = (v - m) / sd
    test = (features[ask] - m) / sd
    perm = np.arange(len(v))
    rng = np.random.default_rng(7717)
    u = probability(h.mean(1))
    cells = pd.DataFrame(dict(state=st[selected], bin=np.digitize(u, np.quantile(u, np.arange(1, 10) / 10))))
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        perm[ix] = rng.permutation(ix)
    preds = []
    coeff = []
    for design, query in ((f[:, :, :0], test[:, :, :0]), (f, test), (f[perm], test)):
        b = weights(h, design, truth[selected])
        p = probability((softmax(b[:6] + query @ b[6:], axis=1) * heads[ask]).sum(1))
        preds.append(p)
        coeff.append(np.r_[b, np.zeros(9 - len(b))])
    return preds, coeff


def worker(tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, g, ids = load_manifest()
    st = states(ids)
    for name in author.CATEGORIES:
        x[name] = pd.Categorical(x[name])
    spec = json.loads(author.PROTOCOL.read_text())["sources"]["tabsil"]
    for tag in tags:
        t, q, s, c, half = plan(tag, ids, y)
        if (OUT / f"{tag}.npz").exists():
            read(tag, ids, y, t, q)
            continue
        query = np.r_[c, q]
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            model = author.make("tabsil", temp, spec)
            model.fit(x.iloc[s].reset_index(drop=True), y[s])
            h, f, orig = native(model, x, query, s, g, y)
            del model
        if (author.OUT / f"tabsil_{tag}.npz").exists():
            np.testing.assert_allclose(orig[len(c) :], author.load("tabsil", tag, ids, y), rtol=0, atol=3e-5)
        ix = np.arange(len(c), len(query))
        arms = [calibrate(h, f, y[c], np.flatnonzero(active), ix, st[query]) for active in (half, ~half)]
        tmp = OUT / f"{tag}.tmp.npz"
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            s=s,
            c=c,
            half=half,
            ids=ids[q],
            labels=y[t],
            support_labels=y[s],
            calibration_labels=y[c],
            heads=h,
            features=f,
            original=orig,
            p=[arm[0] for arm in arms],
            coef=[arm[1] for arm in arms],
            weight=spec["sha256"],
            protocol=sha256(REPORT / "protocol.json"),
        )
        tmp.replace(OUT / f"{tag}.npz")
        print(tag, len(c), len(q), flush=True)


def read(tag, ids, y, t, q):
    tp, qp, s, c, half = plan(tag, ids, y)
    np.testing.assert_array_equal(t, tp)
    np.testing.assert_array_equal(q, qp)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("s", s),
            ("c", c),
            ("half", half),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("support_labels", y[s]),
            ("calibration_labels", y[c]),
            ("protocol", sha256(REPORT / "protocol.json")),
            ("weight", json.loads(author.PROTOCOL.read_text())["sources"]["tabsil"]["sha256"]),
        ):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
        np.testing.assert_allclose(probability(z["heads"].mean(1)), z["original"], rtol=0, atol=3e-5)
    assert p.shape == (2, 3, len(q))
    scores = expit(odds(p).mean(0))
    return scores[:1], scores[None, 1:]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        if sys.argv[1] == "report":
            assess(OUT, REPORT, read, METHODS, "rank_first_tabsil_attention_reliability")
        else:
            worker(sys.argv[1:])
