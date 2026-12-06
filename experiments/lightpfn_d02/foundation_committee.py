"""Train a convex probability committee on new foundation models' held-booking outputs."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_cluster


def source_probabilities(ids, y, known):
    n = len(y)
    with np.load(ART / "causilo_spending_context_full.npz") as spend:
        np.testing.assert_array_equal(spend["ids"], ids)
        local = dict(causilo_default=spend["pooled"][:n], causilo_spending=spend["conditional"][:n])
    with np.load(ART / "tabicl_cluster_context_d02/consensus_aligned.npz") as views:
        np.testing.assert_array_equal(views["ids"], ids[:n])
        np.testing.assert_array_equal(views["y"], y)
        local.update({name: views[name] for name in ("causilo_native", "causilo_local", "tabicl_native", "tabicl_local")})

    def production(name, fields):
        packet = ART / name / "prediction_packet.npz"
        manifest = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
        assert sha256(packet) == manifest["model_sha256"]
        with np.load(packet) as saved:
            np.testing.assert_array_equal(saved["ids"], ids[n:])
            return {alias: saved[key] for alias, key in fields.items()}

    deployed = production("proposal_rank_first_spending_context", {"causilo_default": "pooled", "causilo_spending": "specialist"})
    deployed.update(production("proposal_rank_first_cluster_consensus", {name: name for name in list(local)[2:]}))
    with np.load(ART / "tabfm_1_1_d02/four_member_all_probabilities.npz") as native:
        np.testing.assert_array_equal(native["ids"], ids)
        np.testing.assert_array_equal(native["y"], y)
        np.testing.assert_array_equal(native["known"], known)
        local["google"] = np.full(n, np.nan)
        local["google"][known] = native["comparable_probability"]
        deployed["google"] = native["test_probability"]
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as base:
        np.testing.assert_array_equal(base["ids"], ids)
        old = base["parent"]
    archive = production("proposal_rank_first_causilo_incumbent", {"parent": "parent", "raw": "raw"})
    np.testing.assert_array_equal(old[n:], archive["parent"])
    np.testing.assert_array_equal(deployed["causilo_default"], archive["raw"])
    matrix = np.column_stack([np.r_[local[name], deployed[name]] for name in local])
    assert np.isfinite(matrix[:n][known]).all() and np.isfinite(matrix[n:]).all()
    return list(local), logit(np.clip(matrix, 1.e-6, 1.-1.e-6)), old


def weights(x, y):
    uniform = np.ones(x.shape[1]) / x.shape[1]
    def loss(w):
        a = x @ w
        return (np.logaddexp(0, a*(1.-2.*y)).mean() + .003*np.square(w-uniform).sum(),
                x.T @ (expit(a)-y)/len(y) + .006*(w-uniform))
    fit = minimize(loss, uniform, jac=True, method="SLSQP", bounds=[(0., 1.)]*len(uniform),
                   constraints=[{"type":"eq", "fun":lambda w: w.sum()-1., "jac":lambda w: np.ones_like(w)}],
                   options={"ftol":1.e-11, "maxiter":150})
    assert fit.success
    return fit.x


def run():
    ids, y, anchor, known, later = load_cluster()
    n = len(y)
    names, matrix, old = source_probabilities(ids, y, known)
    with np.load(DESIGN / "design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        fold = d["folds"][0, :n]
    early = known & ~later
    distributions = {}
    learned = np.full(len(ids), np.nan)
    for k in range(5):
        t = np.flatnonzero(early & (fold != k))
        q = np.flatnonzero(known & (fold == k))
        if k == 4:
            np.testing.assert_array_equal(q, np.flatnonzero(later))
            q = np.r_[q, np.arange(n, len(ids))]
        w = weights(matrix[t], y[t])
        distributions[k] = dict(zip(names, w.tolist()))
        learned[q] = matrix[q] @ w
    prior = np.where(old, np.log(2.), -np.log(2.))
    anchor_log = logit(np.clip(anchor, 1e-7, 1-1e-7))
    arms = dict(uniform=matrix.mean(1), learned=learned, protected=learned+prior,
                half_protected=.5*(anchor_log+learned+prior))
    stats = {}
    for tag, logits in arms.items():
        changed = (logits >= 0) != (anchor >= .5)
        correct = (logits[:n] >= 0) == y
        scopes = dict(known=known, later=later, **{f"fold{i}": known & (fold==i) for i in range(5)})
        stats[tag] = {key:dict(rows=int(s.sum()), fixed=int((s&changed[:n]&correct).sum()),
                              harmed=int((s&changed[:n]&~correct).sum()),
                              log_loss=float(np.logaddexp(0, logits[:n][s]*(1-2*y[s])).mean()))
                      for key,s in scopes.items()}
        stats[tag]["test_changes"] = int(changed[n:].sum())
    np.savez_compressed(ART / "foundation_committee_d02.npz", ids=ids, matrix=matrix, old=old, **arms)
    report = dict(reference=59258194, sources=names, weights=distributions, results=stats,
                  design="All seven experts have out-of-booking probabilities and separate production probabilities "
                         "from the full eligible training pool. Fit nonnegative weights summing to one solely on "
                         "earlier bookings' new source scores. Historical champion is absent from estimation. "
                         "Compare the resulting committee alone, with the fixed 2:1 historical vote, and with "
                         "the prespecified halfway update from the current champion to the protected committee. "
                         "Earlier cross-fit source models can share labels across folds; all exclude the historically reused late cohort.")
    (ROOT / "reports/rank_first/foundation_committee.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: (v["known"], v["later"], v["test_changes"]) for k,v in stats.items()}), flush=True)


if __name__ == "__main__":
    run()
