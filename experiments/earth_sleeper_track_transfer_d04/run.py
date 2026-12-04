"""Estimate shared cabin-position residuals of awake and sleeping Earth passengers."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

NAME = "earth_sleeper_track_transfer_d04"
VERSION = "rank_first_awake_to_sleeping_earth_cabin_transfer"
OUT = ART/NAME
REPORT = ROOT/"reports"/NAME
WIDTHS = (16, 64, 256)


def design(ids):
    fields = ["PassengerId", "HomePlanet", "CryoSleep", "Cabin"]
    frame = pd.concat([pd.read_csv(ROOT/f"data/official/{part}.csv", usecols=fields)
                       for part in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    deck, number, side = frame.Cabin.str.extract(r"^([A-Z])/(\d+)/([PS])$").to_numpy().T
    position = pd.to_numeric(number)
    lane = (pd.Series(deck) + pd.Series(side)).fillna("?").to_numpy()
    eligible = frame.HomePlanet.eq("Earth").to_numpy() & (lane != "?")
    asleep = eligible & frame.CryoSleep.eq(True).to_numpy()
    awake = eligible & frame.CryoSleep.eq(False).to_numpy()
    mats = []
    for shift_sources in (False, True):
        rows, cols, weights = [], [], []
        offset = 0
        for name in np.unique(lane[eligible]):
            ix = np.flatnonzero(lane == name)
            x = position[ix].copy()
            length = int(x.max()) + 1
            if shift_sources:
                m = awake[ix]
                x[m] = (x[m] + length//2) % length
            for width in WIDTHS:
                grid = x/width
                left = grid.astype(int)
                mass = grid - left
                for step, w in ((0, 1-mass), (1, mass)):
                    rows.append(ix)
                    cols.append(offset + left + step)
                    weights.append(w / np.sqrt(len(WIDTHS)))
                offset += (length-1)//width + 2
        mats.append(sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                                      shape=(len(frame), offset)))
    assert (mats[0][asleep] != mats[1][asleep]).nnz == 0
    return awake, asleep, mats


def fit_effect(phi, awake, asleep, rows, query, risk, y, shared):
    chosen = rows[(asleep | awake)[rows]] if shared else rows[asleep[rows]]
    x = phi[chosen]
    if shared:
        is_target = asleep[chosen,None]
        # Unit marginal prior variance in either task, half of it shared.
        x = sparse.hstack([x, x.multiply(is_target), x.multiply(~is_target)], format="csr") / np.sqrt(2)
        pred = sparse.hstack([phi[query], phi[query], sparse.csr_matrix(phi[query].shape)],
                             format="csr") / np.sqrt(2)
    else:
        pred = phi[query]
    offset = logit(np.clip(risk[chosen], .001, .999))
    truth = y[chosen]
    def objective(beta):
        eta = offset + x @ beta
        loss = np.sum(np.logaddexp(0., eta)-truth*eta) + 2*(beta@beta)
        grad = x.T @ (expit(eta)-truth) + 4*beta
        return loss, grad
    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options=dict(ftol=1e-13, gtol=1e-7, maxiter=300))
    assert result.success, result.message
    return pred @ result.x


def main():
    ids, y, champion, known, late = load_crossed_region()
    n = len(y)
    awake, asleep, maps = design(ids)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        fold, reserved, group = z["folds"][0,:n], z["reserved"][:n], z["group"]
        np.testing.assert_array_equal(ids, z["ids"])
    report = dict(reference=59326492, method="Use a three-inner-booking-fold teacher's rowwise transport log odds as fixed offsets. Fit L2-regularized linear spline fields on same deck/side at widths 16, 64 and 256 berths. The primary model shares one half of a residual field between awake and sleeping Earth passengers, the other half is task-specific. The matched control trains the identical marginal field on Earth sleepers alone. The negative control shifts the awake coordinates by half a track before joint fitting. Apply half the real-versus-sleeper-only contrast only to Earth sleepers with observed cabins.", gate="Require gains over 59326492 and shifted coordinates, and positive pooled proper-score improvement over 59326492 on the two pilot folds and on the complete five folds.", folds={})
    forecasts = np.full((n, 2), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k=="full" else f"fold{k}"
        learn = np.arange(n) if k=="full" else np.flatnonzero(~reserved & (fold!=k))
        q = np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (fold==k))
        assert not np.isin(group[learn], group[q]).any()
        target = asleep[q]
        ask = q[target]
        with np.load(ART/"tabicl_support_prevalence_d04"/f"{tag}_teacher.npz") as saved:
            np.testing.assert_array_equal(saved["support"], ids[learn])
            risk = np.full(n, np.nan)
            risk[learn] = saved["scores"]
        alone = fit_effect(maps[0], awake, asleep, learn, ask, risk, y, False)
        diff = np.column_stack([fit_effect(mat, awake, asleep, learn, ask, risk, y, True)-alone for mat in maps])
        deltas = np.zeros((len(q), 2))
        deltas[target] = diff
        result = replay(champion[q,None], .5, expit(deltas), .5, 1e-7)
        np.testing.assert_array_equal(result[~target]>=.5,
                                      np.broadcast_to(champion[q[~target],None]>=.5, result[~target].shape))
        np.savez_compressed(OUT/f"{tag}.npz", ids=ids[q], q=q, target=target, alone=alone,
                            real_shifted_logit_contrast=diff, p=result)
        if k=="full":
            report["changed_vs_59326492"] = int(((result[:,0]>=.5)!=(champion[q]>=.5)).sum())
            freeze(ids[q],champion[q],np.full(len(q),.5),expit(deltas[:,0]),result[:,0],report,version=VERSION)
            break
        forecasts[q] = result
        obs = np.isfinite(forecasts[:,0])
        report["folds"][k] = dict(train_sleepers=int(asleep[learn].sum()), train_awake=int(awake[learn].sum()),
                                  query_sleepers=len(ask), delta=comparison(y[ask], champion[ask], result[target,0]))
        report["all"] = comparison(y[obs], champion[:n][obs], forecasts[obs,0])
        report["shifted"] = comparison(y[obs], forecasts[obs,1], forecasts[obs,0])
        report["later"] = comparison(y[late], champion[:n][late], forecasts[late,0])
        a = report["all"]
        eligible = min(a["net"], report["shifted"]["net"])>0 and a["after_log_loss"]<a["before_log_loss"]
        if k == 3:
            np.testing.assert_array_equal(obs, known)
        stop = k in (0,3) and not eligible
        report["status"] = "retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(k, a["net"], report["shifted"]["net"], report["status"], flush=True)
        if stop:
            break


if __name__ == "__main__":
    for folder in (OUT, REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
