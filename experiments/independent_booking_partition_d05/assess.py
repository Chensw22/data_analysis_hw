"""Score a paired native and control adjustment on two independent booking assignments."""

import json
import numpy as np
from experiments.independent_booking_partition_d05.compare import compare
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import load_booking_conformity
from kaggle_workflow import sha256


def assess(out, report_dir, read, methods, version):
    ids, y, parent, known, later = load_booking_conformity()

    def score(alternative):
        return compare(ids, y, parent, known, later, read, methods, alternative)

    historical = score(False)

    def gains(metrics):
        real, sham = [metrics["overall"][methods[0]][arm] for arm in ("real", "sham")]
        return real["transfer"]["net"], sham["transfer"]["net"], real["native"]

    real, sham, native = gains(historical)
    late = historical["later"][methods[0]]["real"]["transfer"]["net"]
    repeat = bool(
        real > max(0, sham)
        and late >= 0
        and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"])
    )
    report = dict(
        reference=59376537,
        protocol=sha256(report_dir / "protocol.json"),
        historical=historical,
        repeat=repeat,
        eligible=False,
    )
    if all((out / f"alt{k}.npz").exists() for k in range(5)):
        alternative = score(True)
        ar, ac, _ = gains(alternative)
        report.update(repartitioned=alternative, eligible=bool(repeat and ar > max(0, ac)))
    if report["eligible"] and (out / "full.npz").exists():
        t = np.arange(len(y))
        q = np.arange(len(y), len(ids))
        old, new = read("full", ids, y, t, q)
        p = replay(parent[q], old[0], new[0, 0], 0.25, 1e-7)
        report["changed"] = int(((p >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(ids[q], parent[q], old[0], new[0, 0], p, report, version=version, weight=0.25)
    (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real, sham, late, native["net"], report["repeat"], report["eligible"], flush=True)
    return report
