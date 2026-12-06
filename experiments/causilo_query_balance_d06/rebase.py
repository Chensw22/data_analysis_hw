"""Independent replay of the frozen weight changes on the later scored partner-feature reference."""

import json
import sys

import numpy as np
import pandas as pd

from evaluate import OUT, REPORT, ROOT, read, comparison, replay, sha256, validate_submission
from scored_partner_incumbent import load, NAME


def run(full=False):
    ids, y, parent, known, late = load()
    roster = np.zeros_like(known)
    scores = np.full((2, len(y)), np.nan)
    result = dict(
        reference=59446939,
        score="0.83633",
        partner_formula_sha256=sha256(ROOT / "reports" / NAME / "selection.json"),
        original_protocol=sha256(REPORT / "protocol.json"),
        mode="Secondary unchanged increments on a later fixed incumbent",
        weight=0.25,
        clip=1e-7,
        folds={},
        input_sha256={},
    )

    def metrics(q):
        return {
            name: comparison(y[q], parent[q], v[q])
            for name, v in zip(("real", "shuffled"), scores, strict=True)
        }

    for k in range(5):
        tag = f"fold{k}"
        q, p, _ = read(tag, ids, y)
        assert not roster[q].any()
        roster[q] = True
        scores[:, q] = np.stack([replay(parent[q], p[0], v, 0.25, 1e-7) for v in p[1:3]])
        result["folds"][tag] = metrics(q)
        result["input_sha256"][tag] = sha256(OUT / (tag + ".npz"))
    np.testing.assert_array_equal(roster, known)
    result["overall"] = metrics(np.flatnonzero(known))
    result["later"] = metrics(np.flatnonzero(late))
    if full:
        q, p, _ = read("full", ids, y)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        result["input_sha256"]["full"] = sha256(OUT / "full.npz")
        name = "partner_exploration"
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        packet = dest / "probabilities.npz"
        np.savez_compressed(
            packet,
            ids=ids[q],
            parent=parent[q],
            uniform=p[0],
            balanced=p[1],
            shuffled=p[2],
            weight=0.25,
            clip=1e-7,
        )
        opts = {}
        with np.load(packet) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            for n, v in zip(("balanced", "shuffled"), p[1:3], strict=True):
                scored = replay(parent[q], p[0], v, 0.25, 1e-7)
                rebuilt = replay(z["parent"], z["uniform"], z[n], z["weight"], z["clip"])
                np.testing.assert_array_equal(scored, rebuilt)
                csv = dest / (n + ".csv")
                pd.DataFrame(dict(PassengerId=ids[q], Transported=scored >= 0.5)).to_csv(csv, index=False)
                m = validate_submission(csv, ROOT / "data/official/test.csv")
                m.update(
                    changes_vs_reference=int(((parent[q] >= 0.5) != (scored >= 0.5)).sum()),
                    reload_difference=0,
                )
                dup = set()
                for rc in (ROOT / "reports").glob("*/online_attempts/*.json"):
                    rec = json.loads(rc.read_text())
                    if rec.get("file_sha256") == m["sha256"]:
                        dup.add(str(rec["submission_ref"]))
                m.update(scored_matches=sorted(dup), csv=str(csv.relative_to(ROOT)))
                opts[n] = m
        result["test"] = dict(packet_sha256=sha256(packet), arms=opts)
    dest = REPORT / "partner_reference.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(result["overall"], result["later"], result.get("test"), flush=True)


if __name__ == "__main__":
    run(full=sys.argv[1:] == ["full"])
