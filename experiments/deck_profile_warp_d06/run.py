"""Forecast from a train-only atlas, freeze the official roster, then score disjoint held bookings."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.causilo_full_control_d03.run import comparison
from experiments.deck_profile_warp_d06.model import DEST, GRID, field, geometry
from experiments.matched_partner_outcome_d06.run import REPORT as PRIOR, nuisance
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission
from scored_partner_incumbent import load

NAME = "deck_profile_warp_d06"
OUT, REPORT = ROOT / "artifacts" / NAME, ROOT / "reports" / NAME
PROTOCOL = REPORT / "protocol.json"
ARMS = ("warp-minus-linear", "sham-minus-linear", "linear", "warp", "sham")
ROUTES = ("linear", "warp", "sham")
SOURCE = Path(__file__).with_name("model.py")


def write(name, pack):
    (REPORT / (name + ".json")).write_text(json.dumps(pack, indent=2, allow_nan=False) + "\n")


def make(tag, raw, extra, y, g, ids, parent):
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    if tag == "full":
        teacher = nuisance(pd.concat([raw, extra], axis=1), y, g, t, q)
        risk = teacher[t]
        source = sha256(Path(sys.modules[nuisance.__module__].__file__))
    else:
        source_path = ROOT / "artifacts/matched_partner_outcome_d06" / (tag + ".npz")
        with np.load(source_path) as z:
            for k, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("protocol", sha256(PRIOR / "protocol.json"))):
                np.testing.assert_array_equal(z[k], val)
            risk = z["p"][:len(t)]
        source = sha256(source_path)
    assert np.isfinite(risk).all()
    _, inv, n = np.unique(g[t], return_inverse=True, return_counts=True)
    weights = 1 / n[inv]
    lanes, coords, knots = geometry(raw, t, weights)
    residual, fisher = y[t] - risk, risk * (1 - risk)
    dest = raw.Destination.to_numpy(str)
    routes = [field(lanes, c, t, q, weights, residual, fisher, g, dest) for c in coords]
    corrections, registration, destinations = (np.stack(a) for a in zip(*routes, strict=True))
    linear, warp, sham = corrections
    all_d = np.stack([warp - linear, sham - linear, linear, warp, sham])
    pp = np.where(all_d == 0, parent[q], expit(logit(parent[q]) + 0.25 * all_d))
    np.testing.assert_array_equal(np.isfinite(registration), np.tile(np.isfinite(registration[0]), (3, 1)))
    np.testing.assert_array_equal(np.isfinite(destinations), np.tile(np.isfinite(destinations[:1]), (3, 1, 1)))
    np.testing.assert_array_equal(pp[:, ~np.isfinite(coords[0, q])], np.tile(parent[q][~np.isfinite(coords[0,q])], (len(ARMS), 1)))
    actual = np.column_stack([dest[q] == c for c in DEST])
    sq_registration = (registration - g[q])**2
    brier = ((destinations - actual)**2).sum(2)
    brier[:, ~actual.any(1)] = np.nan
    tmp = OUT / (tag + ".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, ids=ids[q], labels=y[t], parent=parent[q], risk=risk,
                        knots=knots, sq_registration=sq_registration, brier=brier, p=pp, corrections=all_d,
                        protocol=sha256(PROTOCOL), code=[sha256(Path(__file__)), sha256(SOURCE)], source=source)
    tmp.replace(OUT / (tag + ".npz"))


def read(tag, ids, y, parent):
    t, q = get_rows(tag)
    f = OUT / (tag + ".npz")
    with np.load(f) as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("parent", parent[q]),
                     ("protocol", sha256(PROTOCOL)), ("code", [sha256(Path(__file__)), sha256(SOURCE)])):
            np.testing.assert_array_equal(z[k], v)
        shifts = z["corrections"]
        replay = np.where(shifts == 0, parent[q], expit(logit(parent[q]) + 0.25 * shifts))
        np.testing.assert_array_equal(z["p"], replay)
        return replay, z["sq_registration"], z["brier"], z["knots"]


def markers(register, dest):
    return dict(n_register=int(np.isfinite(register[0]).sum()), n_destination=int(np.isfinite(dest[0]).sum()),
                registration_rmse={name: float(np.sqrt(np.nanmean(a))) for name, a in zip(ROUTES, register, strict=True)},
                destination_brier={name: float(np.nanmean(a)) for name, a in zip(ROUTES, dest, strict=True)})


def freeze(ids, y, baseline):
    _, q = get_rows("full")
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    pp, register, dest, knots = read("full", ids, y, baseline)
    result = {}
    for arm, scores in zip(ARMS, pp, strict=True):
        csv = OUT / (arm + ".csv")
        pd.DataFrame(dict(PassengerId=ids[q], Transported=scores >= 0.5)).to_csv(csv, index=False)
        cert = validate_submission(csv, ROOT / "data/official/test.csv")
        old = set()
        for path in (ROOT / "reports").glob("*/online_attempts/*.json"):
            receipt = json.loads(path.read_text())
            if receipt.get("file_sha256") == cert["sha256"]:
                old.add(str(receipt.get("submission_ref")))
        np.testing.assert_array_equal(pd.read_csv(csv).Transported, scores >= .5)
        result[arm] = dict(**cert, changed=int(((scores >= .5) != (baseline[q] >= .5)).sum()),
                           already_scored=sorted(old), csv=str(csv.relative_to(ROOT)))
    return dict(reference=59446939, tests=result, packet=sha256(OUT / "full.npz"), markers=markers(register, dest),
                protocol=sha256(PROTOCOL), code=[sha256(Path(__file__)), sha256(SOURCE)],
                rms_knot_displacement=dict(zip(ROUTES, np.sqrt(np.nanmean((knots - GRID)**2, axis=(0,2))).tolist(), strict=True)),
                odds_replay_max_error=0)


def partition(prefix, raw, extra, y, g, ids, parent, known, late):
    n = len(y)
    proba, register, dest = np.full((5,n), np.nan), np.full((3,n), np.nan), np.full((3,n), np.nan)
    details = {}
    for k in range(5):
        tag = prefix + str(k)
        _, q = get_rows(tag)
        make(tag, raw, extra, y, g, ids, parent)
        pred, rr, dd, knots = read(tag, ids, y, parent)
        assert np.isnan(proba[:, q]).all()
        proba[:, q], register[:, q], dest[:, q] = pred, rr, dd
        details[tag] = dict(markers=markers(rr, dd), packet=sha256(OUT / (tag + ".npz")),
                            rms_knot_displacement=np.sqrt(np.nanmean((knots - GRID)**2, axis=(0,2))).tolist(),
                            transfer={key:comparison(y[q], parent[q], a) for key, a in zip(ARMS, pred, strict=True)})
    np.testing.assert_array_equal(np.isfinite(proba).all(0), known)
    pack = dict(folds=details)
    for name, mask in (("all", known), ("later", late)):
        pack[name] = dict(markers=markers(register[:,mask], dest[:,mask]),
                          transfer={key:comparison(y[mask],parent[:n][mask],a[mask]) for key,a in zip(ARMS,proba,strict=True)})
    return pack


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        mode, = sys.argv[1:]
        raw, extra, y, g, ids = features()
        ii, yy, base, known, late = load()
        np.testing.assert_array_equal(ii, ids)
        np.testing.assert_array_equal(yy, y)
        if mode == "freeze":
            make("full", raw, extra, y, g, ids, base)
            write("test_freeze", freeze(ids, y, base))
        elif mode == "evaluate":
            frozen = json.loads((REPORT / "test_freeze.json").read_text())
            assert frozen["packet"] == sha256(OUT / "full.npz") and frozen["protocol"] == sha256(PROTOCOL)
            assert frozen["code"] == [sha256(Path(__file__)), sha256(SOURCE)]
            out = {}
            for prefix in ("fold", "alt"):
                if prefix == "alt":
                    ii, yy, base, known, late = load(alternate=True)
                    np.testing.assert_array_equal(ii, ids)
                    np.testing.assert_array_equal(yy, y)
                out[prefix] = partition(prefix, raw, extra, y, g, ids, base, known, late)
            passed = []
            for p in out.values():
                rmse = p["all"]["markers"]["registration_rmse"]
                real = p["all"]["transfer"]["warp-minus-linear"]["net"]
                sham = p["all"]["transfer"]["sham-minus-linear"]["net"]
                passed.append(rmse["warp"] < min(rmse["linear"], rmse["sham"]) and real > max(0, sham)
                              and p["later"]["transfer"]["warp-minus-linear"]["net"] >= 0)
            out["eligible"] = all(passed) and frozen["tests"]["warp-minus-linear"]["changed"] > 0
            write("results", out)
        else:
            raise ValueError(mode)
