"""Test transport corrections supported by independently scaled Inpriora and PredictLM classifiers."""

from pathlib import Path
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.new_foundation_models_d05 import run as small
from experiments.author_ensemble_forecasts_d05 import run as large
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import load_booking_conformity

REPORT = ROOT / "reports/foundation_scale_agreement_d05"
FAMILIES = ("predictlm", "inpriora")


def common(x, y):
    return np.where(np.sign(x) == np.sign(y), np.sign(x) * np.minimum(abs(x), abs(y)), 0.0)


def read(tag, ids, y, state):
    _, q, s, src = small.design(tag, ids, y)
    native = []
    changes = []
    for family in FAMILIES:
        with np.load(small.OUT / f"{family}_{tag}.npz") as z:
            for k, v in (
                ("q", q),
                ("s", s),
                ("ids", ids[q]),
                ("labels", y[s]),
                ("source", sha256(src)),
                ("protocol", sha256(small.REPORT / "protocol.json")),
            ):
                np.testing.assert_array_equal(z[k], v)
            assert z["batch_error"] < 2e-4
            lo = z["p"]
        hi = large.load(family, tag, ids, y)
        native.append(odds(lo))
        changes.append(odds(hi) - odds(lo))
    baseline = np.mean(native, axis=0)
    cells = pd.DataFrame(
        dict(state=state[q], bin=np.digitize(baseline, np.quantile(baseline, np.arange(1, 10) / 10)))
    )
    ix = np.arange(len(q))
    rng = np.random.default_rng(22305)
    for v in cells.groupby(list(cells), sort=True).indices.values():
        ix[v] = rng.permutation(v)
    a, b = changes
    moves = np.stack([common(a, b), common(a, b[ix]), a, b])
    assert np.all(abs(moves[0]) <= np.minimum(abs(a), abs(b)) + 1e-12)
    return expit(baseline), expit(baseline + moves), np.mean(np.sign(a) == np.sign(b))


def report():
    ids, y, champ, known, later = load_booking_conformity()
    st = small.states(ids)
    r = dict(protocol=sha256(REPORT / "protocol.json"), repeat=False, eligible=False)
    names = ("common", "sham", "predictlm_alone", "inpriora_alone")
    for pref in ("fold", "alt"):
        tags = [pref + str(k) for k in range(5)]
        if not all(
            (d / f"{f}_{t}.npz").is_file() for d in (small.OUT, large.OUT) for f in FAMILIES for t in tags
        ):
            continue
        native = np.full((5, len(y)), np.nan)
        held = {}
        agree = {}
        for tag in tags:
            _, q = get_rows(tag)
            b, p, a = read(tag, ids, y, st)
            native[:, q] = np.vstack([b, p])
            agree[tag] = float(a)
            for n, base in large.references(tag, ids, y, champ).items():
                if n not in held:
                    held[n] = np.full((5, len(y)), np.nan)
                held[n][:, q] = np.vstack([base, replay(base, b, p, 0.25, 1e-7)])
        mask = known if pref == "fold" else np.ones(len(y), bool)
        np.testing.assert_array_equal(np.isfinite(native), np.broadcast_to(mask, native.shape))
        summary = {"sign_agreement_by_fold": agree}
        for n, m in (("overall", mask), ("later", later)):

            def scores(head):
                return {
                    name: comparison(y[m], head[0, m], p[m]) for name, p in zip(names, head[1:], strict=True)
                }

            summary[n] = {"native": scores(native)} | {key: scores(v) for key, v in held.items()}
        r[pref] = summary
        ref = "scored" if pref == "fold" else "four_model"
        v = summary["overall"][ref]
        raw = summary["overall"]["native"]["common"]
        passes = v["common"]["net"] > max(0, v["sham"]["net"])
        if pref == "fold":
            r["repeat"] = bool(
                passes
                and summary["later"][ref]["common"]["net"] >= 0
                and (raw["net"] > 0 or raw["after_log_loss"] < raw["before_log_loss"])
            )
        else:
            r["eligible"] = bool(
                r["repeat"] and passes and summary["overall"]["causilo"]["common"]["net"] >= 0
            )
    if r["eligible"] and all(
        (d / f"{f}_full.npz").is_file() for d in (small.OUT, large.OUT) for f in FAMILIES
    ):
        b, p, _ = read("full", ids, y, st)
        _, q = get_rows("full")
        score = replay(champ[q], b, p[0], 0.25, 1e-7)
        chk = odds(champ[q]) + 0.25 * (odds(p[0]) - odds(b))
        np.testing.assert_array_equal(chk >= 0, score >= 0.5)
        csv = pd.DataFrame(dict(PassengerId=ids[q], Transported=chk >= 0)).to_csv(index=False).encode()
        digest = hashlib.sha256(csv).hexdigest()
        signed = {
            json.loads(f.read_text())["file_sha256"]
            for f in (ROOT / "reports").glob("*/online_attempts/*.json")
        }
        morning = json.loads((ROOT / "reports/booking_graph_variation_d05/morning_release.json").read_text())[
            "csv_sha256"
        ]
        r["full"] = dict(
            sha256=digest,
            unique=digest not in signed | {morning},
            receipt_hashes=len(signed),
            changed=int(np.sum((score >= 0.5) != (champ[q] >= 0.5))),
        )
        if r["full"]["unique"]:
            freeze(
                ids[q],
                champ[q],
                b,
                p[0],
                score,
                r,
                version="rank_first_foundation_scale_agreement",
                weight=0.25,
            )
            assert (
                large.ART / "proposal_rank_first_foundation_scale_agreement" / "submission.csv"
            ).read_bytes() == csv
    if "fold" not in r:
        raise FileNotFoundError("Historical native forecasts have not all arrived")
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r["repeat"], r["eligible"], flush=True)
    return r


if __name__ == "__main__":
    report()
