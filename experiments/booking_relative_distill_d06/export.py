"""Freeze the registered full-test relative-odds forecast in the standard submission layout."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_relative_distill_d06.run import OUT, REPORT, PROTOCOL, project
from kaggle_workflow import sha256, validate_submission
from experiments.frozen_export_inventory_d06.audit import decisions


def export():
    version = 'rank_first_booking_relative_distill'
    name = 'proposal_' + version
    art, signed = ROOT/'artifacts'/name, ROOT/'reports'/name
    full = json.loads((REPORT/'full.json').read_text())
    results = json.loads((REPORT/'results.json').read_text())
    assert results['nominated'] and not full['official_matches'] and not full['local_matches']
    for path in [art,signed]:
        path.mkdir(exist_ok=True)
    packet = art/'prediction_packet.npz'
    original_pack = OUT/'full.npz'
    if not packet.exists():
        shutil.copyfile(original_pack, packet)
    assert sha256(packet)==sha256(original_pack)==full['packet_sha256']
    csv = art/'submission.csv'
    if not csv.exists():
        shutil.copyfile(OUT/'full_replay.csv',csv)
    assert sha256(csv)==sha256(OUT/'full_replay.csv')==full['file']['sha256']
    with np.load(packet) as z:
        ids, p, parent, bank = (z[k] for k in ('ids','p','parent','bank'))
        delta = .25*(z['utility'][1]-z['utility'][0])
        restored = parent.copy()
        groups = ids.astype('U4')
        for g in np.unique(groups[bank>=0]):
            ix = np.flatnonzero(groups==g)
            zval = logit(parent[ix])+delta[ix]
            target = parent[ix].sum()
            # Independent bisection versus the training code's Brent solve.
            lo,hi = -delta[ix].max()-1e-8, -delta[ix].min()+1e-8
            for _ in range(65):
                mid = (lo+hi)/2
                if expit(zval+mid).sum() < target:
                    lo = mid
                else:
                    hi = mid
            restored[ix] = expit(zval+(lo+hi)/2)
        np.testing.assert_allclose(restored,p[1],atol=2e-15,rtol=0)
        np.testing.assert_array_equal(decisions(csv,ids),restored>=.5)
        independent_error = float(np.max(abs(restored-p[1])))
        orders = {g: np.flatnonzero(groups == g) for g in np.unique(groups[bank >= 0])}
        exact, count_error = project(parent, z['utility'][1] - z['utility'][0], orders)
        np.testing.assert_array_equal(exact, p[1])
        prob_file = art/'test_probabilities.csv'
        pd.DataFrame(dict(PassengerId=ids,probability=p[1],reload_probability=exact)).to_csv(prob_file,index=False)
        f = pd.read_csv(prob_file, float_precision='round_trip')
        np.testing.assert_array_equal(f.PassengerId, ids)
        np.testing.assert_array_equal(f.probability,p[1])
        np.testing.assert_array_equal(f.reload_probability,exact)
    manifest = dict(**validate_submission(csv, ROOT/'data/official/test.csv'),version=version,
                    training_rows=8693,model_sha256=sha256(packet),reload_difference=float(np.max(abs(exact-p[1]))),
                    independent_bisection_max_error=independent_error,booking_sum_max_error=count_error,changed=full['changes'])
    selection = dict(version=version, reference='59446939', protocol_sha256=sha256(PROTOCOL),
                     results_sha256=sha256(REPORT/'results.json'), protocol=str(PROTOCOL.relative_to(ROOT)),
                     validation=str((REPORT/'results.json').relative_to(ROOT)), full=full,
                     mechanism='Within-booking relative soft odds learned exclusively from the opposite query bank. Apply a quarter real-minus-self score to the recipient and enforce original expected order total.',
                     partitions={k:{name:{arm:results[k][name][arm] for arm in ('real','sham')} for name in ('overall','historical_late_cohort')} for k in ('fold','alt')})
    for folder in (art,signed):
        for key,data in [('manifest',manifest),('selection',selection)]:
            path=folder/(key+'.json')
            path.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':
    export()
