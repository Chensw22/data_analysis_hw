"""Reconcile the cumulative held votes, official exports and restorable recurrent weights."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.receipt_exception_d05.coverage import remaining as prior
from experiments.receipt_exception_d05.evaluate import average
from experiments.tabloop_d05.evaluate import read
from experiments.tabloop_d05.regional import inputs
from experiments.tabloop_d05.source import MODEL, FILES, REPO, REV, digest
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity, verified_packet

REPORT = ROOT / "reports/booking_chain_d05"


def remaining():
    previous, held, vote, eligible = prior()
    ids, y, best, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    wrong = y[known] != vote
    assert int((eligible & wrong).sum()) == previous["remaining"]
    ix = pd.Index(held)
    banks = {}

    def add(key, people, p):
        pos = ix.get_indexer(people)
        assert pos.min() >= 0 and len(np.unique(pos)) == len(pos) and np.isfinite(p).all()
        arr = banks.setdefault(key, np.full(len(held), np.nan))
        assert np.isnan(arr[pos]).all()
        arr[pos] = p

    for k in range(5):
        tag = f"fold{k}"
        with np.load(ART / "booking_chain_d05" / f"{tag}.npz") as z:
            q = z["q"]
            active = z["active"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            for i, arm in enumerate(("observed", "permuted")):
                for key in ("old", "new"):
                    add(f"chain_{key}_{arm}", ids[q[active]], z[key][i, active])
        with np.load(ART / "booking_chain_d05" / f"{tag}_pairs.npz") as z:
            np.testing.assert_array_equal(z["q"], q)
            matched = np.isin(q, z["ask"])
            for arm, p in zip(("context", "constant", "permuted"), z["new"]):
                add("pair_" + arm, ids[q[matched]], p[matched])
        direct, head = read(tag, ids, y, q)
        for depth, p in head.items():
            add(f"recurrent_{depth}", ids[q], p)
        _, (_, regional, _) = inputs(tag, ids, y, q)
        add("recurrent_regional", ids[q], regional)
        for i, arm in enumerate(("true", "random")):
            with np.load(ART / "risk_subclasses_d05" / f"{tag}_{i}.npz") as z:
                np.testing.assert_array_equal(z["q"], q)
                raw = z["joint"].reshape(-1, 2, 2)
                flag = z["query_flag"].astype(int)
                marg = raw[:, 1].sum(1)
                cond = raw[np.arange(len(q)), 1, flag] / raw.sum(1)[np.arange(len(q)), flag]
                for name, p in (("margin", marg), ("conditional", cond), ("mean", average(marg, cond))):
                    add(f"subclass_{arm}_{name}", ids[q], p)
            with np.load(ART / "risk_subclasses_d05" / f"{tag}_balanced.npz") as z:
                np.testing.assert_array_equal(z["q"], q)
                b = z["joint"][i, :, 2:].sum(1)
            add(f"balanced_{arm}", ids[q], b)
            add(f"average_{arm}", ids[q], average(marg, b))

    def count(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    dissent = {k: np.isfinite(p) & ((p >= 0.5) != vote) for k, p in banks.items()}
    union = np.logical_or.reduce(list(dissent.values()))
    keys = [
        "chain_new_observed",
        "pair_context",
        "subclass_true_mean",
        "average_true",
        "recurrent_6",
        "recurrent_regional",
    ]
    main = np.logical_or.reduce([dissent[k] for k in keys])
    report = dict(
        prior_errors=previous["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=count(union),
        primary_union=count(main),
        remaining=int((eligible & wrong & ~union).sum()),
        heads={k: dict(evaluated=int(np.isfinite(p).sum()), **count(dissent[k])) for k, p in banks.items()},
        note="Native hard votes on held training passengers only. For peer models only eligible linked passengers contribute. Related variants and controls are counted once per passenger in the union.",
    )
    return report, held, vote, eligible & ~union


def exports():
    name = "proposal_rank_first_booking_chain_evidence"
    manifest = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
    parent = "proposal_rank_first_crossfit_conformity_ranks"
    verified_packet(parent, "prediction_packet.npz", "59376537", "0.83586")
    csv = ART / name / "submission.csv"
    assert csv.read_bytes() == (ART / parent / "submission.csv").read_bytes()
    assert (
        sha256(csv) == manifest["sha256"]
        and sha256(ART / name / "prediction_packet.npz") == manifest["model_sha256"]
    )
    scored = "proposal_rank_first_recurrent_tabular"
    packet, official = verified_packet(scored, "prediction_packet.npz", "59381250", "0.83352")
    with np.load(packet) as z:
        from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay

        p = replay(z["parent"], z["old"], z["new"], z["weight"].item(), z["clip"].item())
        np.testing.assert_array_equal(official.PassengerId, z["ids"])
        np.testing.assert_array_equal(official.Transported, p >= 0.5)
    return dict(
        equivalent=dict(
            proposal=name, existing_ref="59376537", rows=manifest["rows"], sha256=manifest["sha256"]
        ),
        scored=dict(
            proposal=scored,
            ref="59381250",
            score="0.83352",
            rows=len(p),
            model_sha256=sha256(packet),
            csv_sha256=sha256(ART / scored / "submission.csv"),
        ),
    )


def retire():
    weight = MODEL / "stage3-10k.ckpt"
    note = ROOT / "reports/tabloop_d05/retirement.json"
    if not weight.exists():
        assert json.loads(note.read_text())["sha256"] == FILES[weight.name]
        return
    assert json.loads((ROOT / "reports/tabloop_d05/regional.json").read_text())["full_fit"] is False
    assert weight.is_file() and not weight.is_symlink() and weight.stat().st_nlink == 1
    assert digest(weight) == FILES[weight.name] and weight.stat().st_size == 41661752
    retained = exports()["scored"]
    folder = ART / "tabloop_d05"
    names = [f"fold{k}_region{c}.npz" for k in range(5) for c in range(6)]
    names += [f"fold{k}_loop.npz" for k in range(5)] + [
        "full_loop.npz",
        "fold4_original.npz",
        "fold0_original.npz",
    ]
    evidence = dict(
        removed=str(weight.relative_to(ROOT)),
        bytes=weight.stat().st_size,
        sha256=FILES[weight.name],
        source=f"https://huggingface.co/{REPO}/resolve/{REV}/{weight.name}",
        retained=retained,
        restore=".venv/bin/python experiments/tabloop_d05/source.py",
        forecasts={n: sha256(folder / n) for n in names},
    )
    tmp = note.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2) + "\n")
    weight.unlink()
    tmp.replace(note)


if __name__ == "__main__":
    audit, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REPORT / "official_exports.json").write_text(json.dumps(exports(), indent=2) + "\n")
    if "--retire" in sys.argv:
        retire()
    print(audit["any_native"], audit["remaining"])
