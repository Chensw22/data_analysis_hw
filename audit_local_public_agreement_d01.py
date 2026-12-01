"""Audit aggregate generalization of historically selected releases against their actual scored parents."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT
from export_receipt_and_consensus_review_n30 import NAME as FIFTH
from five_scored_releases_d01 import load
from route_archived_challenges_by_passenger_d01 import OUT as ROUTER, REFS, names_for_day
from three_tied_releases_n30 import data
from verify_missing_age_distribution_n29 import edit as missing_age

REPORT = ROOT/'reports/nov23_matched_learning_curve/audit_local_public_agreement_d01.json'
FIRST = 'proposal_n29_cabin_basket_concordance'
THIRD = 'proposal_n30_routed_consensus_age_receipt'


def read(relative):
    return json.loads((ROOT/'reports'/relative).read_text())


def run():
    ids,y,fifth,known,later,_,_ = load()
    frame,old_y,_,old_ids,_,_,base,_,_,same = data()
    np.testing.assert_array_equal(old_y,y)
    np.testing.assert_array_equal(old_ids,ids)
    n = len(y)
    rows = {'all':known,'later':later}
    def total(prediction):
        return {k:int((prediction[:n][m]==y[m]).sum()) for k,m in rows.items()}
    first = base['random']
    with np.load(ART/'nov29_marginalize_missing_registration/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        third = first ^ (~missing_age(a['random'],a['missing'],first) & ~same['random'])
    models = {FIRST:total(first),THIRD:total(third),FIFTH:total(fifth)}
    replay = read('nov23_matched_learning_curve/route_archived_challenges_by_passenger_d01.json')['official_distances']
    lookup = names_for_day()
    for ref in REFS:
        models[lookup[ref]] = {k:models[FIFTH][k]+replay[ref][k]['fixed']-replay[ref][k]['harmed'] for k in rows}
    paid = 'proposal_d01_paid_balanced_matches'
    sel = 'proposal_d01_route_archived_challenges_by_passenger'
    for name,local in [(paid,read(paid+'/selection.json')['local']),
                       (sel,read(sel+'/selection.json')['validation']['random'])]:
        models[name] = {k:models[FIFTH][k]+local[k]['fixed']-local[k]['harmed'] for k in rows}
    def score(name):
        return float(read(name+'/followup_result.json')['score'])
    result = []
    for name in [*[lookup[k] for k in REFS],paid,sel]:
        manifest = read(name+'/manifest.json')
        # The destination exporter also lists an auxiliary component; its decision
        # baseline, explicitly recorded in the export, is the first scored leader.
        parent = FIRST if name==lookup[REFS[4]] else next(iter(manifest['parents']))
        validated = read(parent+'/manifest.json')['sha256']
        assert validated==manifest['parents'][parent]
        delta = {k:models[name][k]-models[parent][k] for k in rows}
        result.append(dict(name=name,parent=parent,test_changes=manifest['changed'],local_net=delta,
                           local_pp=100*delta['all']/known.sum(),later_pp=100*delta['later']/later.sum(),
                           public=score(name),public_parent=score(parent),public_pp=100*(score(name)-score(parent))))
    summary = dict(versions=len(result),up_locally=sum(int(r['local_net']['all']>0) for r in result),
                   up_public=sum(int(r['public_pp']>0) for r in result),
                   flat_public=sum(int(r['public_pp']==0) for r in result),
                   down_public=sum(int(r['public_pp']<0) for r in result),
                   local_positive_and_public_nonpositive=sum(int(r['local_pp']>0 and r['public_pp']<=0) for r in result))
    report = dict(summary=summary,rows=result,
                  method='Replay the 10 Nov 30 releases and two Dec 1 releases on the same 8,532 local records, '
                  'then compare each to its actual scored decision parent. Use published aggregate scores only. '
                  'These are correlated, preselected releases, not a random or blind sample of models. '
                  'Results diagnose historical selection optimism, not a passenger-specific public label.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(summary,[(r['local_net']['all'], round(r['public_pp'],3)) for r in result])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
