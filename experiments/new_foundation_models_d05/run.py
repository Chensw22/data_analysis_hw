"""Run two public native pretrained classifiers against a matched single-member TabICL."""

from pathlib import Path
import gc
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.replicated_exclusion_d05.run import states
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_regional_background_d04.run import freeze
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "new_foundation_models_d05"
REPORT = ROOT / "reports" / OUT.name
CATEGORIES = ("HomePlanet", "Destination", "CryoSleep", "VIP", "Deck", "Side")


def design(tag, ids, y):
    t, q = get_rows(tag)
    if tag.startswith("alt"):
        path = ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        with np.load(path) as z:
            s = z["anchor"]
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["anchor_labels"], y[s])
    else:
        path = ART / "tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
        with np.load(path) as z:
            s = z["support"]
            for k, v in (
                ("ask", q),
                ("query_ids", ids[q]),
                ("support_ids", ids[s]),
                ("support_labels", y[s]),
            ):
                np.testing.assert_array_equal(z[k], v)
    assert (
        len(np.unique(s)) == 2048
        and np.isin(s, t).all()
        and not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    )
    return t, q, s, path


def source(family):
    spec = json.loads((REPORT / "protocol.json").read_text())[family]
    if family == "inpriora":
        path = ART / "inpriora_d05"
        code = path / "source"
        weight = path / "release" / spec["file"]
    else:
        path = ART / "predictlm_v2_d05"
        code = path / "source"
        weight = code / spec["file"]
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code, text=True).strip()
    assert rev == spec["code_rev"] and sha256(weight) == spec["sha256"]
    return code, weight


def worker(family, tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest

    x, y, _, ids = load_manifest()
    if family != "tabicl":
        code, weight = source(family)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for tag in tags:
        t, q, s, path = design(tag, ids, y)
        dest = OUT / f"{family}_{tag}.npz"
        if dest.exists():
            with np.load(dest) as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                np.testing.assert_array_equal(z["labels"], y[s])
                assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z[
                    "source"
                ].item() == sha256(path)
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            if family == "inpriora":
                sys.path.insert(0, str(code / "src"))
                from inpriora import InprioraClassifier

                model = InprioraClassifier(
                    n_estimators=1,
                    model_path=str(weight.parent),
                    device="cpu",
                    amp=False,
                    cache="repr",
                    random_seed=441,
                )
            elif family == "predictlm":
                from predictlm_v2 import PredictLMClassifier

                model = PredictLMClassifier(
                    n_members=1, weights_dir=str(weight.parent), device="cpu", budget_gib=2, work_dir=folder
                )
            else:
                from experiments.tabicl_row_representation_d03.run import estimator

                model = estimator(1, False)
            table = x.copy()
            for col in CATEGORIES:
                if family == "tabicl":
                    table[col] = table[col].astype(object).where(table[col].notna(), np.nan)
                else:
                    table[col] = pd.Categorical(table[col])
            model.fit(table.iloc[s].reset_index(drop=True), y[s])
            np.testing.assert_array_equal(model.classes_, [0, 1])

            def predict(model, loc):
                out = np.asarray(model.predict_proba(table.iloc[loc].reset_index(drop=True)), dtype=float)
                assert (
                    out.shape == (len(loc), 2) and np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
                )
                np.testing.assert_allclose(out.sum(1), 1, atol=2e-5)
                return out[:, 1]

            p = np.concatenate([predict(model, v) for v in np.array_split(q, (len(q) + 255) // 256)])
            spot = np.unique(np.linspace(0, len(q) - 1, 13, dtype=int))
            error = np.max(abs(p[spot] - predict(model, q[spot])))
            assert error < 2e-4, error
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            s=s,
            q=q,
            ids=ids[q],
            labels=y[s],
            source=sha256(path),
            protocol=sha256(REPORT / "protocol.json"),
            p=p,
            batch_error=error,
        )
        tmp.replace(dest)
        print(family, tag, len(q), error, flush=True)
        del model
        gc.collect()


def read(family, tag, ids, y, t, q, state):
    a, b, s, src = design(tag, ids, y)
    np.testing.assert_array_equal(t, a)
    np.testing.assert_array_equal(q, b)

    def read_cache(name):
        with np.load(OUT / f"{name}_{tag}.npz") as z:
            for k, v in (
                ("t", t),
                ("q", q),
                ("s", s),
                ("ids", ids[q]),
                ("labels", y[s]),
                ("source", sha256(src)),
            ):
                np.testing.assert_array_equal(z[k], v)
            assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z["batch_error"] < 2e-4
            return z["p"]

    if tag.startswith("alt"):
        base = read_cache("tabicl")
    else:
        with np.load(src) as z:
            base = z["p"]
    updated = read_cache(family)
    delta = odds(updated) - odds(base)
    rng = np.random.default_rng(5515)
    strata = pd.DataFrame(
        dict(state=state[q], tier=np.digitize(base, np.quantile(base, np.arange(1, 11) / 11)))
    )
    perm = np.arange(len(q))
    for v in strata.groupby(list(strata), sort=True).indices.values():
        perm[v] = rng.permutation(v)
    return base, np.stack([updated, expit(odds(base) + delta[perm])])


def evaluate(family):
    ids, y, champ, known, later = load_booking_conformity()
    state = states(ids)
    result = dict(family=family, protocol=sha256(REPORT / "protocol.json"), eligible=False)
    for alt in (False, True):
        prefix = "alt" if alt else "fold"
        if not all((OUT / f"{family}_{prefix}{k}.npz").exists() for k in range(5)):
            continue
        n = len(y)
        parents = np.full((3 if alt else 1, n), np.nan)
        bases = np.full(n, np.nan)
        heads = np.full((2, n), np.nan)
        for k in range(5):
            tag = prefix + str(k)
            t, q = get_rows(tag)
            base, p = read(family, tag, ids, y, t, q, state)
            bases[q] = base
            heads[:, q] = p
            if alt:
                root = ART / "independent_booking_partition_d05"
                src = root / f"fold{k}.npz"
                with (
                    np.load(src) as a,
                    np.load(root / f"fold{k}_context_reference.npz") as c,
                    np.load(root / f"fold{k}_readouts.npz") as b,
                ):
                    np.testing.assert_array_equal(c["ids"], ids[q])
                    assert c["source"].item() == b["source"].item() == sha256(src)
                    ensemble = expit(
                        odds(np.stack([a["regional"], a["tree"], c["causal"], c["tree"]])).mean(0)
                    )
                    parents[:, q] = [b["parent"], ensemble, c["causal"]]
            else:
                parents[0, q] = champ[q]
        mask = np.ones(n, bool) if alt else known
        np.testing.assert_array_equal(np.isfinite(bases), mask)
        info = {}
        for name, m in (("overall", mask), ("later", later)):
            info[name] = {"native": comparison(y[m], bases[m], heads[0, m])}
            for parent, pname in zip(
                parents, ("two_model", "four_model", "causilo") if alt else ("scored",), strict=True
            ):
                pred = replay(parent[m], bases[m], heads[:, m], 0.25, 1e-7)
                info[name][pname] = {
                    arm: comparison(y[m], parent[m], v) for arm, v in zip(("real", "sham"), pred, strict=True)
                }
        result["repartitioned" if alt else "historical"] = info
    hist = result["historical"]
    raw = hist["overall"]["native"]
    old = hist["overall"]["scored"]
    result["repeat"] = bool(
        old["real"]["net"] > max(0, old["sham"]["net"])
        and hist["later"]["scored"]["real"]["net"] >= 0
        and (raw["net"] > 0 or raw["after_log_loss"] < raw["before_log_loss"])
    )
    if "repartitioned" in result:
        v = result["repartitioned"]["overall"]["two_model"]
        result["eligible"] = bool(result["repeat"] and v["real"]["net"] > max(0, v["sham"]["net"]))
    if result["eligible"] and (OUT / f"{family}_full.npz").exists():
        t, q = get_rows("full")
        before, after = read(family, "full", ids, y, t, q, state)
        p = replay(champ[q], before, after[0], 0.25, 1e-7)
        result["changed"] = int(((p >= 0.5) != (champ[q] >= 0.5)).sum())
        freeze(
            ids[q], champ[q], before, after[0], p, result, version=f"rank_first_matched_{family}", weight=0.25
        )
    (REPORT / f"{family}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        family,
        old["real"]["net"],
        old["sham"]["net"],
        raw["net"],
        result["repeat"],
        result["eligible"],
        flush=True,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    family = sys.argv[1]
    with threadpool_limits(1):
        if sys.argv[2] == "report":
            evaluate(family)
        else:
            worker(family, sys.argv[2:])
