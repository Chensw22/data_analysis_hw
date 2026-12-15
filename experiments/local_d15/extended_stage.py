"""Reconstruct the original correction stages and vote inputs on the extended queries."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import historical_gap as hg, mitra_extend as me
from experiments.local_d15.keep_vote import et, sv, rv, equal, fr

PROTOCOL = "8258edfe"
OUT = me.OUT.parent / PROTOCOL
COMP = me.OUT.parent / "72926699"


def roster():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    cell = fr.cv.at.profiles(x, g)[0]
    missing = cell[: len(y)] == 4
    for k in range(5):
        _, q = sv.get_rows(f"fold{k}")
        missing[q] = False
    equal(missing.sum(), 140)
    return args, cell, missing


def inputs(args, cell, missing):
    x, y, g, ids = args
    plans = hg.partitions(*args, missing)
    registered = x.Deck.notna().to_numpy(bool)
    fixed, _ = fr.rn.recover(x, ids)
    pairs = list(zip(*(fr.rn.material(b, g, cell, registered) for b in [x, fixed]), strict=True))
    design = np.c_[
        fr.booking3_eval.inputs(x, g)[0],
        x.CabinNumber.to_numpy(),
        x.Side.eq("S").fillna(False).to_numpy(float),
    ]
    data = rv.designs(ids)
    for k in range(5):
        tag = f"fold{k}"
        t, q = sv.get_rows(tag)
        with np.load(sv.CACHE / f"same_vote_{tag}.npz") as z:
            for key, val in dict(t=t, q=q, ids=ids[q], labels=y[t]).items():
                equal(z[key], val)
            raw, inner, stages = z["raw"], z["inner"], z["stages"]
            ranked = z["ranked"]
        n = len(q)
        labels = np.full(len(y), -1)
        labels[t] = y[t]
        eta, baseline, _ = sv.layers(tag, ids, labels, t, q)
        equal(baseline, raw)
        u = q
        if k < 4:
            train, u, new, _, _ = plans[k]
            equal(train, t)
            equal(u[:n], q)
            equal(new[:, :n], raw)
            with np.load(COMP / f"plan{k}.npz") as plan:
                equal(plan["ask"], u[n:])
            raw = new
        assert not np.intersect1d(g[t], g[u]).size
        first, _ = sv.global_scores(tag, t, u, ids)
        teacher = fr.booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
        shift = fr.rn.offsets(pairs, t, u, y[t], teacher)[0][0]
        score = sv.submit_replay.predict(x, g, ids, t, y[t], u, raw)
        full_stages = np.stack([score[name] for name in et.STAGES])
        full_inner = et.calibrate(x, g, ids, t, y[t], u, raw) if len(u) > n else inner
        errors = {}
        for label, new, old in (
            ("inner", full_inner, inner),
            ("stages", full_stages, stages),
            ("ranked", score["ranked"], ranked),
        ):
            errors[label] = float(np.max(abs(new[..., :n] - old)))
            np.testing.assert_allclose(new[..., :n], old, atol=1e-10, rtol=0)
        active = cell[u] == 4
        np.testing.assert_allclose(score["ranked"][active], raw[:2, active].mean(0), atol=1e-10, rtol=0)
        scores, values = rv.refit(data, y, t, u)
        yield (
            k,
            errors,
            dict(
                t=t,
                u=u,
                ids=ids[u],
                n=n,
                first=first,
                eta=eta,
                stages=full_stages,
                inner=full_inner,
                ranked=score["ranked"],
                shift=shift,
                scores=scores,
                values=values,
            ),
        )


def run():
    args, cell, missing = roster()
    OUT.mkdir(exist_ok=True)
    panels = []
    seen = np.zeros(len(args[1]), int)
    for k, errors, packet in inputs(args, cell, missing):
        path = OUT / f"stage{k}.npz"
        new = packet["u"][packet["n"] :]
        seen[new] += 1
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **packet)
        with np.load(temp) as z:
            for key, v in packet.items():
                equal(z[key], v)
        temp.replace(path)
        panels.append(
            dict(fold=k, checked=packet["n"], added=len(new), maximum_error=errors, sha256=me.sha(path))
        )
        print(k, len(new), errors, flush=True)
    equal(seen, missing.astype(int))
    info = dict(
        protocol=PROTOCOL,
        stages=et.STAGES,
        folds=panels,
        limits="Only the Earth nonpayer group is evaluated. The old query votes are not inserted. No label from the expanded query is used to fit the model.",
    )
    (me.REPORT / "extended_stage.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
