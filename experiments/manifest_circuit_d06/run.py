"""Learn manifest and receipt dependence conditional on transport class."""

from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.manifest_circuit_d06.model import Circuit, encode
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ART = ROOT / "artifacts/manifest_circuit_d06"
REPORT = ROOT / "reports" / ART.name
ARMS = ("true", "shuffled")


def verify():
    model = Circuit([[2]] * 4, 182, 2)
    rows = np.array(list(product(range(2), repeat=4)))
    blocks = [rows[:, j:j+1] for j in range(4)]
    parents = [4, 4, 5, 5, 6, 6]
    expected = np.zeros(len(rows))
    posterior_counts = np.zeros((7, len(rows), 2))
    for state in product(range(2), repeat=7):
        probability = np.full(len(rows), model.prior[state[6]])
        for child, parent in enumerate(parents):
            probability *= model.edge[child][state[parent], state[child]]
        for j, col in enumerate(rows.T):
            probability *= model.emission[j][0][state[j], col]
        expected += probability
        for j in range(7):
            posterior_counts[j, :, state[j]] += probability
    true, cut = model.density(blocks)
    np.testing.assert_allclose(true, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(true.sum(), 1.)
    square = true.reshape(4, 4)
    np.testing.assert_allclose(cut, np.outer(square.sum(1), square.sum(0)).ravel(), atol=1e-14, rtol=0)
    mass, actual, edges = model.expectation(blocks)
    np.testing.assert_allclose(actual, posterior_counts / mass[None, :, None], atol=1e-13, rtol=0)
    for child, parent in enumerate(parents):
        np.testing.assert_allclose(edges[child].sum(0), actual[child].sum(0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(edges[child].sum(1), actual[parent].sum(0), atol=1e-12, rtol=0)


def fold(tag, data):
    raw, y, group, ids, center = data
    train, q = get_rows(tag)
    assert not np.isin(group[train], group[q]).any()
    path = ART / (tag + ".npz")
    protocol = sha256(REPORT / "protocol.json")
    if not path.exists():
        blocks, cards = encode(raw, train)
        mass = np.empty((2, 2, 2, len(q)))  # true/shuffled model, class, intact/cut, passenger
        histories = np.empty((2, 2, 32))
        for target in (0, 1):
            sample = train[y[train] == target]
            order = np.random.default_rng(52961 + target).permutation(sample)
            for arm in range(2):
                source = [block[order if arm and j >= 2 else sample] for j, block in enumerate(blocks)]
                model = Circuit(cards, 17382 + target)
                histories[arm, target] = model.fit(source)
                mass[arm, target] = model.density([block[q] for block in blocks])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=q, ids=ids[q], t=train, labels=y[train], mass=mass, em=histories, protocol=protocol)
        tmp.replace(path)
    with np.load(path) as z:
        for key, value in (("q", q), ("ids", ids[q]), ("t", train), ("labels", y[train]), ("protocol", protocol)):
            np.testing.assert_array_equal(z[key], value)
        mass = z["mass"]
        assert np.all(np.diff(z["em"], axis=2) >= -1e-6)
    assert np.all(np.isfinite(mass) & (mass > 0) & (mass < 1))
    prior = (y[train].sum() + 1) / (len(train) + 2)
    log_mass = np.log(mass)
    logits = logit(prior) + log_mass[:, 1] - log_mass[:, 0]
    base = references(tag, ids, y, center)["four_model"] if tag.startswith("alt") else center[q]
    # The conditional evidence ratio cancels the class prior and both block marginals.
    effect = logits[:, 0] - logits[:, 1]
    moved = replay(base, .5, expit(effect), .25, 1e-7)
    return q, base, expit(logits), moved, log_mass, effect, sha256(path)


def assess(prefix, data, known, late):
    y = data[1]
    f = {}
    metrics = {}
    batches = []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, native, moved, lm, _, f[tag] = fold(tag, data)
        observed = np.stack([lm[:, value, :, :] for value in (0, 1)])
        index = np.arange(len(q))
        # Rowwise log P(manifest | known outcome), axes arm, intact/cut, passenger.
        actual = observed[y[q], :, :, index].transpose(1, 2, 0)
        batches.append((q, base, native, moved, actual))
        metrics[tag] = {arm: comparison(y[q], base, p) for arm, p in zip(ARMS, moved)}
        print(tag, [metrics[tag][a]["net"] for a in ARMS], flush=True)
    q, base, native, moved, actual = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    r = {"files": f, "folds": metrics}
    for label, use in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        r[label] = {}
        for i, arm in enumerate(ARMS):
            r[label][arm] = dict(native=comparison(y[q[use]], native[i, 1, use], native[i, 0, use]),
                                 transfer=comparison(y[q[use]], base[use], moved[i, use]),
                                 intact_feature_nll=float(-actual[i, 0, use].mean()),
                                 cut_feature_nll=float(-actual[i, 1, use].mean()))
    return r


def main():
    verify()
    raw, y, group, ids = load_manifest()
    order, labels, members, known, late = load_members()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(labels, y)
    data = raw, y, group, ids, members.mean(0)
    r = {"protocol": sha256(REPORT / "protocol.json")}
    for prefix, scope in (("fold", known), ("alt", np.ones_like(known))):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    a, b = (r[k]["overall"]["true"] for k in ("fold", "alt"))
    h, v = a["transfer"]["net"], b["transfer"]["net"]
    r["eligible"] = (min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["true"]["transfer"]["net"] >= 0
                     and all(row["intact_feature_nll"] < row["cut_feature_nll"] for row in (a, b)))
    if r["eligible"]:
        q, base, _, moved, _, effect, r["full"] = fold("full", data)
        freeze(ids[q], base, np.full(len(q), .5), expit(effect[0]), moved[0], r, version="rank_first_joint_manifest_circuit", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
