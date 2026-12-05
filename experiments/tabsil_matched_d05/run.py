"""Transfer the same-support TabSil improvement over TabICL and check new booking folds."""

from pathlib import Path
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.new_foundation_models_d05 import run as single
from experiments.causilo_regional_background_d04.run import freeze
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import load_booking_conformity

REPORT = ROOT / "reports/tabsil_matched_d05"


def pair(tag, ids, y, st):
    _, q, s, source = single.design(tag, ids, y)
    if tag.startswith("alt"):
        path = single.OUT / f"tabicl_{tag}.npz"
        with np.load(path) as z:
            for k, v in (
                ("s", s),
                ("ids", ids[q]),
                ("labels", y[s]),
                ("source", sha256(source)),
                ("protocol", sha256(single.REPORT / "protocol.json")),
            ):
                np.testing.assert_array_equal(z[k], v)
            b = z["p"]
    else:
        with np.load(source) as z:
            b = z["p"]
    p = author.load("tabsil", tag, ids, y)
    delta = odds(p) - odds(b)
    perm = np.arange(len(q))
    rng = np.random.default_rng(5515)
    cells = pd.DataFrame(dict(state=st[q], tier=np.digitize(b, np.quantile(b, np.arange(1, 11) / 11))))
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        perm[ix] = rng.permutation(ix)
    return b, np.stack([p, expit(odds(b) + delta[perm])])


def main():
    ids, y, champ, known, later = load_booking_conformity()
    st = single.states(ids)
    r = dict(protocol=sha256(REPORT / "protocol.json"), repeat=False, eligible=False)
    for pref in ("fold", "alt"):
        tags = [pref + str(k) for k in range(5)]
        if not all(
            (author.OUT / f"tabsil_{tag}.npz").exists()
            and (pref == "fold" or (single.OUT / f"tabicl_{tag}.npz").exists())
            for tag in tags
        ):
            continue
        held = {}
        native = np.full((2, len(y)), np.nan)
        folds = {}
        for tag in tags:
            _, q = get_rows(tag)
            b, p = pair(tag, ids, y, st)
            native[:, q] = np.vstack([b, p[0]])
            folds[tag] = {}
            for name, parent in author.references(tag, ids, y, champ).items():
                v = replay(parent, b, p, 0.25, 1e-7)
                if name not in held:
                    held[name] = np.full((3, len(y)), np.nan)
                held[name][:, q] = np.vstack([parent, v])
                folds[tag][name] = [comparison(y[q], parent, a)["net"] for a in v]
        mask = known if pref == "fold" else np.ones(len(y), bool)
        np.testing.assert_array_equal(np.isfinite(native), np.broadcast_to(mask, native.shape))
        summary = {"fold_net_real_sham": folds}
        for label, m in (("overall", mask), ("later", later)):
            summary[label] = {"native": comparison(y[m], native[0, m], native[1, m])}
            for name, (parent, real, sham) in held.items():
                summary[label][name] = {
                    arm: comparison(y[m], parent[m], v[m]) for arm, v in (("real", real), ("sham", sham))
                }
        r[pref] = summary
        ref = "scored" if pref == "fold" else "four_model"
        stats = summary["overall"][ref]
        raw = summary["overall"]["native"]
        gain = stats["real"]["net"] > max(0, stats["sham"]["net"])
        if pref == "fold":
            r["repeat"] = bool(
                gain
                and summary["later"][ref]["real"]["net"] >= 0
                and (raw["net"] > 0 or raw["after_log_loss"] < raw["before_log_loss"])
            )
        else:
            r["eligible"] = bool(r["repeat"] and gain and summary["overall"]["causilo"]["real"]["net"] >= 0)
    if r["eligible"] and (author.OUT / "tabsil_full.npz").exists():
        _, q = get_rows("full")
        b, p = pair("full", ids, y, st)
        adjusted = replay(champ[q], b, p[0], 0.25, 1e-7)
        chk = odds(champ[q]) + 0.25 * (odds(p[0]) - odds(b))
        np.testing.assert_array_equal(adjusted >= 0.5, chk >= 0)
        csv = pd.DataFrame(dict(PassengerId=ids[q], Transported=chk >= 0)).to_csv(index=False).encode()
        digest = hashlib.sha256(csv).hexdigest()
        scored = {
            json.loads(f.read_text())["file_sha256"]
            for f in (ROOT / "reports").glob("*/online_attempts/*.json")
        }
        scheduled = json.loads(
            (ROOT / "reports/booking_graph_variation_d05/morning_release.json").read_text()
        )["csv_sha256"]
        r["full"] = dict(
            sha256=digest,
            unique=digest not in scored | {scheduled},
            receipt_hashes=len(scored),
            changed=int(np.sum((adjusted >= 0.5) != (champ[q] >= 0.5))),
        )
        if r["full"]["unique"]:
            freeze(ids[q], champ[q], b, p[0], adjusted, r, version="rank_first_tabsil_matched", weight=0.25)
            assert (author.ART / "proposal_rank_first_tabsil_matched" / "submission.csv").read_bytes() == csv
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print(
        r["fold"]["overall"]["scored"]["real"]["net"],
        r["fold"]["overall"]["scored"]["sham"]["net"],
        r["repeat"],
        r["eligible"],
        flush=True,
    )
    return r


if __name__ == "__main__":
    main()
