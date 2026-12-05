"""Learn agreement patterns of three views using outcomes and full-teacher errors as targets."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, fit
from experiments.tabicl_receipt_auth_d05.worker import predict
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "view_disagreement_codes_d05"
REPORT = ROOT / "reports" / OUT.name


def teachers(tag, x, y, ids, t, q):
    source = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    query_source = ART / "hypothetical_difficulty_d05" / f"{tag}_teachers.npz"
    with np.load(source) as a, np.load(query_source) as b:
        np.testing.assert_array_equal(ids[t], a["train"])
        np.testing.assert_array_equal(ids[t], a["support"])
        np.testing.assert_array_equal(q, b["q"])
        np.testing.assert_array_equal(ids[q], b["ids"])
        assert b["source"].item() == sha256(source)
        inner = a["inner"]
        full = np.r_[a["scores"], b["p"].mean(0)]
    path = OUT / f"{tag}_teachers.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["t"], t)
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["inner"], inner)
            np.testing.assert_array_equal(z["prob"][0], full)
            return z["prob"]
    xx = x.copy()
    for c in CATEGORIES:
        xx[c] = xx[c].fillna("__MISSING__").astype(str)
    fees = [*FEES, "TotalPaid"]
    pp = [full]
    for table in (xx.drop(columns=fees), xx[fees]):
        training = np.empty(len(t))
        outer = []
        for k in np.unique(inner):
            a, b = t[inner != k], t[inner == k]
            assert not np.intersect1d(ids[a].astype("U4"), ids[b].astype("U4")).size
            model = fit(table, y, a)
            training[inner == k] = model.predict_proba(table.iloc[b])[:, 1]
            outer.append(model.predict_proba(table.iloc[q])[:, 1])
        pp.append(np.r_[training, np.mean(outer, axis=0)])
    prob = np.array(pp)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[np.r_[t, q]],
        labels=y[t],
        prob=prob,
        inner=inner,
        source=sha256(source),
        query_source=sha256(query_source),
    )
    tmp.replace(path)
    return prob


def train(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    p = teachers(tag, x, y, ids, t, q)
    votes = p >= 0.5
    pattern = (votes[1] != votes[0]).astype(int) + 2 * (votes[2] != votes[0]).astype(int)
    pos = np.searchsorted(t, s)
    np.testing.assert_array_equal(t[pos], s)
    visit = np.r_[pos, np.arange(len(t), len(t) + len(q))]
    code, full = pattern[visit], votes[0, visit]
    actual = code[: len(s)]
    fake = actual.copy()
    rng = np.random.default_rng(3281)
    cells = pd.DataFrame(dict(y=y[s], full=full[: len(s)], home=x.iloc[s].HomePlanet.fillna("?").to_numpy()))
    for members in cells.groupby(list(cells), sort=True).indices.values():
        fake[members] = rng.permutation(actual[members])
    source = sha256(OUT / f"{tag}_teachers.npz")
    path = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if path.exists():
        with np.load(path) as z:
            assert z["source"].item() == source and z["protocol"].item() == proto
            np.testing.assert_array_equal(z["codes"], [actual, fake])
        return
    scores = []
    for a in (actual, fake):
        arm = []
        for target in (y[s], y[s] ^ full[: len(s)]):
            labels = 4 * target.astype(int) + a
            observed = np.unique(labels)
            pred = predict(x.iloc[s], labels, x, q)
            mass = np.zeros((len(q), 8))
            mass[:, observed] = pred
            arm.append(mass)
        scores.append(arm)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        ids=ids[q],
        support=ids[s],
        labels=y[s],
        teacher_vote=full,
        query_code=code[len(s) :],
        codes=[actual, fake],
        joint=scores,
        source=source,
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, np.bincount(actual, minlength=4).tolist(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            train(tag)
