"""Evaluate the three fixed FlexTab recipes and replay eligible full-data exports."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.new_foundation_models_d05.run import design, odds, states
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission

OUT = ROOT / "artifacts/flextab_d06"
REPORT = ROOT / "reports/flextab_d06"
MODES = ("native", "mixture", "matched")


def recipes(members, baseline, native):
    mean = np.mean(members, axis=0)
    return np.stack([native, .8 * mean + .2 * native, replay(mean, baseline, native, .25, 1e-7)])


def shuffled(risk, state):
    cells = pd.DataFrame(dict(state=state, score=np.digitize(risk, np.quantile(risk, np.arange(1,10)/10))))
    permutation = np.arange(len(risk))
    rng = np.random.default_rng(66061)
    for ix in cells.groupby(["state", "score"], sort=True).indices.values():
        permutation[ix] = rng.permutation(ix)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(risk)))
    return permutation


def read(tag, ids, y):
    t, q, s, source = design(tag, ids, y)
    assert np.isin(s, t).all()
    with np.load(OUT / (tag + ".npz")) as z:
        expected = dict(s=s, q=q, ids=ids[q], labels=y[s], protocol=sha256(REPORT / "protocol.json"),
                        weights=sha256(REPORT / "source.json"), source=sha256(source),
                        inference=sha256(Path(__file__).with_name("cached.py")))
        for key, value in expected.items():
            np.testing.assert_array_equal(z[key], value)
        native = z["p"]
    with np.load(source) as z:
        baseline = z["p"]
    assert native.shape == baseline.shape == (len(q),)
    assert np.isfinite(native).all() and ((native >= 0) & (native <= 1)).all()
    return q, baseline, native


def measure(mask, y, mean, base, real, sham):
    result = {}
    for i, name in enumerate(MODES):
        result[name] = {"real": comparison(y[mask], mean[mask], real[i, mask]),
                        "shuffle": comparison(y[mask], mean[mask], sham[i, mask])}
    result["native_vs_tabicl"] = comparison(y[mask], base[mask], real[0, mask])
    return result


def export(mode, ids, y, members, result):
    q, baseline, native = read("full", ids, y)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    version = "rank_first_flextab_" + mode
    archive, report = (ROOT / root / ("proposal_" + version) for root in ("artifacts", "reports"))
    for directory in (archive, report):
        directory.mkdir(exist_ok=True)
    packet = archive / "prediction_packet.npz"
    data = dict(ids=ids[q], members=members[:, q], baseline=baseline, native=native, mode=mode)
    if not packet.exists():
        np.savez_compressed(packet, **data)
    idx = MODES.index(mode)
    p = recipes(members[:,q], baseline, native)[idx]
    with np.load(packet) as z:
        for key, value in data.items():
            np.testing.assert_array_equal(z[key], value)
        restored = recipes(z["members"], z["baseline"], z["native"])[MODES.index(z["mode"].item())]
    np.testing.assert_array_equal(p, restored)
    csv = archive / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[q], Transported=p >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[q], probability=p, reload_probability=restored)).to_csv(
        archive / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=version,
                    training_rows=len(y), context_rows=2048, reload_difference=0, model_sha256=sha256(packet),
                    full_source=sha256(OUT / "full.npz"),
                    changed=int(((members[:,q].mean(0) >= .5) != (p >= .5)).sum()))
    selection = dict(version=version, recipe=mode, protocol=sha256(REPORT / "protocol.json"), parents=MEMBERS,
                     full_context=2048, overall=result["overall"][mode], later=result["later"][mode],
                     held_source_hashes=result["held_source_hashes"])
    for directory in (archive, report):
        for file, item in (("selection.json", selection), ("manifest.json", manifest)):
            (directory / file).write_text(json.dumps(item, indent=2) + "\n")
    duplicate = []
    for receipt in (ROOT / "reports").glob("*/online_attempts/*.json"):
        record = json.loads(receipt.read_text())
        if record.get("file_sha256") == manifest["sha256"]:
            duplicate.append(record.get("submission_ref"))
    return dict(proposal="proposal_" + version, model="prediction_packet.npz", changed=manifest["changed"],
                sha256=manifest["sha256"], matching_submission_refs=duplicate)


def main():
    ids, y, members, known, late = load_members()
    state = states(ids)
    mean = members[:, :len(y)].mean(0)
    base = np.full(len(y), np.nan)
    real = np.full((3,len(y)), np.nan)
    sham = real.copy()
    result = dict(protocol=sha256(REPORT / "protocol.json"), reference=MEMBERS, folds={}, held_source_hashes={})
    for k in (4, 0, 1, 2, 3):
        tag = f"fold{k}"
        q, b, p = read(tag, ids, y)
        base[q] = b
        real[:,q] = recipes(members[:,q], b, p)
        perm = shuffled(mean[q], state[q])
        sham[:2,q] = recipes(members[:,q], b, p[perm])[:2]
        shift = (odds(p) - odds(b))[shuffled(b, state[q])]
        sham[2,q] = expit(odds(mean[q]) + .25 * shift)
        result["folds"][tag] = measure(q, y, mean, base, real, sham)
        result["held_source_hashes"][tag] = sha256(OUT / (tag + ".npz"))
    np.testing.assert_array_equal(np.isfinite(real), np.broadcast_to(known, real.shape))
    np.testing.assert_array_equal(np.isfinite(sham), np.broadcast_to(known, sham.shape))
    for name, mask in (("overall", known), ("later", late)):
        result[name] = measure(mask, y, mean, base, real, sham)
    result["eligible"] = []
    result["exports"] = {}
    relative = result["overall"]["native_vs_tabicl"]
    for mode in MODES:
        pair = result["overall"][mode]
        better = pair["real"]["net"] > max(0, pair["shuffle"]["net"]) and result["later"][mode]["real"]["net"] >= 0
        if mode == "matched":
            better &= relative["net"] > 0 or relative["after_log_loss"] < relative["before_log_loss"]
        if better:
            result["eligible"].append(mode)
            if (OUT / "full.npz").exists():
                result["exports"][mode] = export(mode, ids, y, members, result)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print({s: (result["overall"][s]["real"]["net"],result["overall"][s]["shuffle"]["net"],
               result["later"][s]["real"]["net"]) for s in MODES}, result["eligible"], flush=True)


if __name__ == "__main__":
    main()
