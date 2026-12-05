"""Evaluate absolute author forecasts with whole-booking holdouts and a matched reassignment."""

from pathlib import Path
import json
import sys
import tempfile
import time
import resource

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.new_foundation_models_d05.run import CATEGORIES, design, source
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.replicated_exclusion_d05.run import states
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "author_ensemble_forecasts_d05"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
WEIGHT = 0.2


def rows(family, tag, ids, y):
    t, q = get_rows(tag)
    s = design(tag, ids, y)[2] if family == "tabsil" else t
    assert len(np.unique(s)) == len(s) and int(s.max()) < len(y) and np.isin(s, t).all()
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    return t, q, s


def make(family, folder, spec):
    if family == "tabsil":
        import zipfile

        release = ART / "tabsil_15_d05"
        wheel = release / "tabsil-0.2.2-py3-none-any.whl"
        assert (
            sha256(wheel) == spec["wheel_sha256"] and sha256(release / "model.safetensors") == spec["sha256"]
        )
        assert (
            sha256(release / "config.json")
            == "0b8d2571eafd8318fae0cb90cde0ad057946fabb619333bd98cc589288b749ea"
        )
        with zipfile.ZipFile(wheel) as package:
            for name in package.namelist():
                if name.startswith("tabsil/") and name.endswith(".py"):
                    assert (release / "package" / name).read_bytes() == package.read(name)
        sys.path.insert(0, str(release / "package"))
        from tabsil import TabSilClassifier

        return TabSilClassifier(model=release, n_estimators=1, random_state=441, device="cpu")
    code, weight = source(family)
    if family == "inpriora":
        sys.path.insert(0, str(code / "src"))
        from inpriora import InprioraClassifier

        return InprioraClassifier(
            model_path=str(weight.parent),
            n_estimators=8,
            batch_size=1,
            device="cpu",
            amp=False,
            cache="repr",
            random_seed=441,
            n_jobs=2,
            offline=True,
        )
    from predictlm_v2 import PredictLMClassifier

    return PredictLMClassifier(
        n_members=8, device="cpu", weights_dir=str(weight.parent), budget_gib=2, work_dir=folder
    )


def load(family, tag, ids, y):
    t, q, s = rows(family, tag, ids, y)
    with np.load(OUT / f"{family}_{tag}.npz") as z:
        for key, target in (
            ("t", t),
            ("q", q),
            ("s", s),
            ("ids", ids[q]),
            ("labels", y[s]),
            ("protocol", sha256(PROTOCOL)),
        ):
            np.testing.assert_array_equal(z[key], target)
        assert (
            z["p"].shape == (len(q),) and np.isfinite(z["p"]).all() and ((z["p"] >= 0) & (z["p"] <= 1)).all()
        )
        assert z["batch_error"].item() < 2e-4
        return z["p"]


def worker(family, tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, _, ids = load_manifest()
    for col in CATEGORIES:
        x[col] = pd.Categorical(x[col])
    spec = json.loads(PROTOCOL.read_text())["sources"][family]
    for tag in tags:
        dest = OUT / f"{family}_{tag}.npz"
        if dest.exists():
            load(family, tag, ids, y)
            continue
        t, q, s = rows(family, tag, ids, y)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            model = make(family, folder, spec)
            model.fit(x.iloc[s].reset_index(drop=True), y[s])
            np.testing.assert_array_equal(model.classes_, [0, 1])
            if family == "inpriora":
                assert model.n_samples_in_ == len(s) and model.n_estimators_actual_ == spec["members"]
            if family == "tabsil":
                assert len(model.y_trains_) == len(model.preprocessors_) == spec["members"]
                for permuted, prep in zip(model.y_trains_, model.preprocessors_, strict=True):
                    np.testing.assert_array_equal(permuted, prep.member.class_permutation[y[s]])

            def predict(estimator, v):
                p = np.asarray(estimator.predict_proba(x.iloc[v].reset_index(drop=True)), float)
                assert p.shape == (len(v), 2) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
                return p[:, 1]

            chunk = 512
            p = np.concatenate([predict(model, q[i : i + chunk]) for i in range(0, len(q), chunk)])
            spots = np.linspace(0, len(q) - 1, 11, dtype=int)
            error = float(np.max(np.abs(p[spots] - predict(model, q[spots]))))
            assert error < 2e-4, error
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            s=s,
            labels=y[s],
            ids=ids[q],
            p=p,
            batch_error=error,
            protocol=sha256(PROTOCOL),
            weight=spec["sha256"],
            seconds=time.monotonic() - start,
            rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        tmp.replace(dest)
        print(family, tag, len(s), len(q), round(time.monotonic() - start, 1), error, flush=True)
        del model


def references(tag, ids, y, champ):
    if not tag.startswith("alt"):
        return {"scored": champ[get_rows(tag)[1]]}
    k = int(tag[3:])
    root = ART / "independent_booking_partition_d05"
    src = root / f"fold{k}.npz"
    with np.load(src) as a, np.load(root / f"fold{k}_context_reference.npz") as b:
        q = a["q"]
        np.testing.assert_array_equal(b["ids"], ids[q])
        np.testing.assert_array_equal(b["labels"], y[b["t"]])
        assert sha256(src) == b["source"].item()
        four = expit(odds(np.stack([a["regional"], a["tree"], b["causal"], b["tree"]])).mean(0))
        return {"four_model": four, "causilo": b["causal"]}


def mixture(base, p, st):
    perm = np.arange(len(p))
    cells = pd.DataFrame(dict(state=st, bin=np.digitize(base, np.quantile(base, np.arange(1, 10) / 10))))
    rng = np.random.default_rng(5817)
    for v in cells.groupby(list(cells), sort=True).indices.values():
        perm[v] = rng.permutation(v)
    return replay(base, base, np.stack([p, p[perm]]), WEIGHT, 1e-7)


def report(family):
    from sklearn.metrics import log_loss
    from experiments.receipt_exception_d05.scored import load as exception
    from experiments.subclass_evidence_d05.scored import load as difficulty
    from experiments.receipt_pair_density_d05.scored import load as receipt

    ids, y, champ, known, later = load_booking_conformity()
    state = states(ids)
    result = dict(protocol=sha256(PROTOCOL), family=family, repeat=False, eligible=False)
    for prefix in ("fold", "alt"):
        tags = [prefix + str(k) for k in range(5)]
        if not all((OUT / f"{family}_{tag}.npz").is_file() for tag in tags):
            continue
        extra = {}
        if prefix == "fold":
            for name, loader in (("59379002", exception), ("59382556", difficulty), ("59382812", receipt)):
                ii, yy, b, kn, lt = loader()
                for a, v in ((ii, ids), (yy, y), (kn, known), (lt, later)):
                    np.testing.assert_array_equal(a, v)
                extra[name] = b
        preds = np.full(len(y), np.nan)
        totals = {}
        folds = {}
        for tag in tags:
            _, q = get_rows(tag)
            p = load(family, tag, ids, y)
            parents = references(tag, ids, y, champ) | {n: b[q] for n, b in extra.items()}
            assert np.isnan(preds[q]).all()
            preds[q] = p
            folds[tag] = {}
            for name, b in parents.items():
                m = mixture(b, p, state[q])
                if name not in totals:
                    totals[name] = np.full((3, len(y)), np.nan)
                totals[name][:, q] = np.vstack([b, m])
                folds[tag][name] = [comparison(y[q], b, v)["net"] for v in m]
        mask = known if prefix == "fold" else np.ones(len(y), bool)
        np.testing.assert_array_equal(np.isfinite(preds), mask)
        summary = {"fold_net_real_sham": folds}
        for label, use in (("overall", mask), ("later", later)):
            summary[label] = {
                "native": {
                    "rows": int(use.sum()),
                    "correct": int(((preds[use] >= 0.5) == y[use]).sum()),
                    "log_loss": float(log_loss(y[use], preds[use])),
                }
            }
            for name, (base, real, sham) in totals.items():
                summary[label][name] = {
                    key: comparison(y[use], base[use], v[use]) for key, v in (("real", real), ("sham", sham))
                }
        result[prefix] = summary
        ref = "scored" if prefix == "fold" else "four_model"
        stat = summary["overall"][ref]
        passed = stat["real"]["net"] > max(0, stat["sham"]["net"])
        if prefix == "fold":
            result["repeat"] = bool(passed and summary["later"][ref]["real"]["net"] >= 0)
        else:
            result["eligible"] = bool(
                result["repeat"] and passed and summary["overall"]["causilo"]["real"]["net"] >= 0
            )
    if result["eligible"] and (OUT / f"{family}_full.npz").is_file():
        import hashlib
        from experiments.causilo_regional_background_d04.run import freeze
        from kaggle_workflow import validate_submission

        p = load(family, "full", ids, y)
        t, q = get_rows("full")
        np.testing.assert_array_equal(t, np.arange(len(y)))
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        score = replay(champ[q], champ[q], p, WEIGHT, 1e-7)
        independent = expit((1 - WEIGHT) * odds(champ[q]) + WEIGHT * odds(p))
        np.testing.assert_allclose(independent, score, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(score >= 0.5, independent >= 0.5)
        csv = (
            pd.DataFrame(dict(PassengerId=ids[q], Transported=independent >= 0.5))
            .to_csv(index=False)
            .encode()
        )
        digest = hashlib.sha256(csv).hexdigest()
        recorded = {
            json.loads(f.read_text())["file_sha256"]
            for f in (ROOT / "reports").glob("*/online_attempts/*.json")
        }
        scheduled = json.loads(
            (ROOT / "reports/booking_graph_variation_d05/morning_release.json").read_text()
        )["csv_sha256"]
        result["full"] = {
            "sha256": digest,
            "changes": int(np.sum((champ[q] >= 0.5) != (score >= 0.5))),
            "unique": digest not in recorded | {scheduled},
            "receipt_hashes": len(recorded),
        }
        if result["full"]["unique"]:
            version = f"rank_first_author_{family}"
            freeze(ids[q], champ[q], champ[q], p, score, result, version=version, weight=WEIGHT)
            exported = ART / f"proposal_{version}" / "submission.csv"
            assert exported.read_bytes() == csv and validate_submission(
                exported, ROOT / "data/official/test.csv"
            )["rows"] == len(q)
    (REPORT / f"{family}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(family, result["repeat"], result["eligible"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    family, *modes = sys.argv[1:]
    if modes == ["report"]:
        report(family)
    else:
        worker(family, modes)
