"""Use conditional partner-choice probabilities as passenger outcome evidence."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import NAMES
from experiments.booking_party_matching_d06.pairs import candidate_cells, manifest
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/partner_choice_conditional_d06"
REPORT = ROOT / "reports" / ART.name
LINKS = ART.parent / "booking_party_matching_d06/pairs.npz"


def design(x, g):
    full, _, _, group, _ = manifest(ROOT)
    np.testing.assert_array_equal(g, group)
    choices = {}
    for a, b in candidate_cells(full):
        choices.update((k, b) for k in a)
        choices.update((k, a) for k in b)
    with np.load(LINKS) as z:
        chosen = dict(zip(z["booking"], z["real"], strict=True))
    summaries = np.full((g.max() + 2, len(NAMES)), np.nan)
    for k, v in full.items():
        summaries[k] = v.summary
    options = [choices.get(k, [-1]) for k in g]
    sizes = np.array([len(v) for v in options])
    own = np.repeat(np.arange(len(g)), sizes)
    other = np.concatenate(options)
    hit = (np.repeat([chosen[k] for k in g], sizes) == other)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    np.testing.assert_array_equal(np.add.reduceat(hit.astype(int), starts), 1)
    repeated = x.iloc[own].reset_index(drop=True)
    table = pd.concat([repeated, pd.DataFrame(summaries[other], columns=NAMES)], axis=1)
    table["PartnerDistance"] = np.where(other >= 0, np.log1p(np.abs(other - g[own])), 0.)
    return table, own, hit, sizes


def logchoice(scores, sizes, hit):
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    highest = np.maximum.reduceat(scores, starts)
    summands = np.exp(scores - np.repeat(highest, sizes))
    normalizer = highest + np.log(np.add.reduceat(summands, starts))
    result = scores[hit] - normalizer
    assert np.all(result <= 1e-10)
    np.testing.assert_allclose(result[sizes == 1], 0., atol=1e-12)
    return result


def generate(tag, data):
    table, own, hit, sizes, y, ids, g, strata, _ = data
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    assert np.all(np.diff(q) > 0)
    rank_rows = np.isin(own, t[sizes[t] > 1])
    ask = np.isin(own, q)
    group = own[rank_rows]
    training, query = table.loc[rank_rows], table.loc[ask]
    categories = [c for c in table if c in CATEGORIES]
    use_rows = np.unique(group)
    known = np.full(len(ids), -1, int)
    known[use_rows] = y[use_rows]
    shuffled = known.copy()
    rng = np.random.default_rng(51513)
    for c in np.unique(strata[use_rows]):
        rows = use_rows[strata[use_rows] == c]
        shuffled[rows] = rng.permutation(known[rows])
    assert not np.any(known[q] >= 0)
    log_mass = []
    for label in (known, shuffled, None):
        features = training if label is None else training.assign(Hypothesis=label[group])
        model = CatBoostRanker(iterations=300, depth=5, learning_rate=.05, l2_leaf_reg=5,
                               loss_function="QuerySoftMax", random_seed=441, thread_count=1,
                               allow_writing_files=False, verbose=False)
        pool = Pool(features, hit[rank_rows].astype(int), group_id=group, cat_features=categories, thread_count=1)
        model.fit(pool)
        def read(frame):
            scores = model.predict(frame, thread_count=1)
            return logchoice(scores, sizes[q], hit[ask])
        if label is None:
            p = read(query)
            log_mass.append([p, p.copy()])
        else:
            log_mass.append([read(query.assign(Hypothesis=k)) for k in (0, 1)])
    path = ART / (tag + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, q=q, t=t, ids=ids[q], labels=y[t], usable=sizes[q] > 1,
                        logmass=log_mass, link=sha256(LINKS), protocol=sha256(REPORT / "protocol.json"))
    tmp.replace(path)


def forecast(tag, data):
    _, _, _, sizes, y, ids, _, _, parents = data
    t, q = get_rows(tag)
    path = ART / (tag + ".npz")
    if not path.exists():
        generate(tag, data)
    with np.load(path) as z:
        for k, val in (("q", q), ("t", t), ("ids", ids[q]), ("labels", y[t]), ("usable", sizes[q] > 1),
                       ("link", sha256(LINKS)), ("protocol", sha256(REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[k], val)
        mass = z["logmass"]
    base = parents[int(tag.startswith("alt"))][q]
    effect = mass[:2, 1] - mass[:2, 0]
    moved = replay(base, .5, expit(effect), .25, 1e-7)
    return q, base, mass, effect, moved, sha256(path)


def assess(prefix, data, scope, late):
    _, _, _, sizes, y, *_ = data
    batches, r = [], {"files": {}, "folds": {}}
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, mass, _, moved, r["files"][tag] = forecast(tag, data)
        batches.append((q, base, mass, moved))
        r["folds"][tag] = [comparison(y[q], base, p)["net"] for p in moved]
        print(tag, r["folds"][tag], flush=True)
    q, base, mass, moved = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for label, mask in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        selected = mask & (sizes[q] > 1)
        idx = np.flatnonzero(selected)
        r[label] = {arm: comparison(y[q[mask]], base[mask], moved[j, mask]) for j, arm in enumerate(("real", "shuffled"))}
        r[label]["eligible_rows"] = int(selected.sum())
        r[label]["choice_nll"] = {arm: float(-mass[j, y[q[idx]].astype(int), idx].mean()) for j, arm in enumerate(("real", "shuffled", "unconditioned"))}
    return r


def main():
    raw, y, g, ids = load_manifest()
    for c in CATEGORIES:
        raw[c] = raw[c].fillna("?").astype(str)
    _, home = np.unique(raw.HomePlanet, return_inverse=True)
    strata = home * 4 + 2 * (raw[FEES].to_numpy() > 0).any(1) + (raw.BookingSize.to_numpy() > 1)
    order, labels, parent, known, late = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(labels, y)
    data = (*design(raw, g), y, ids, g, strata, (parent, alt))
    r = {"protocol": sha256(REPORT / "protocol.json"), "reference": "59446939"}
    q, test_base, _, effect, moved, r["full"] = forecast("full", data)
    r["test_changes"] = ((moved >= .5) != (test_base >= .5)).sum(1).tolist()
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[p]["overall"]["real"]["net"] for p in ("fold", "alt"))
    loss = r["fold"]["overall"]["choice_nll"]
    r["eligible"] = (min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["real"]["net"] >= 0
                     and r["test_changes"][0] > 0 and loss["real"] < loss["unconditioned"])
    if r["eligible"]:
        freeze(ids[q], test_base, np.full(len(q), .5), expit(effect[0]), moved[0], r, version="rank_first_partner_choice_likelihood", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
