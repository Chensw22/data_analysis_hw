"""Verify the recorded odds updates directly, including historical tree correction overlap."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_regional_background_d04.run import freeze
from experiments.frozen_export_inventory_d06.audit import decisions
from scored_partner_incumbent import load as strongest
from kaggle_workflow import sha256
OUT=ROOT/'artifacts/tabicl_partner_fields_d06';REPORT=ROOT/'reports'/OUT.name
def rd(p):return json.loads(p.read_text())
def raw_odds(p):
    p=p.clip(1e-7,1-1e-7)
    return p/(1-p)
def probability(odds):
    return odds/(1.+odds)

def main():
    ids,y,m,known,late=load_members()
    results=rd(REPORT/'results.json');holder=rd(REPORT/'full.json')
    peak=[];errors=[];changes={};transformed=[]
    for scope,prefix,mask in [('historical','fold',known),('alternate','alt',np.ones(len(y),bool))]:
        _,_,champ,_,_=strongest(alternate=prefix=='alt')
        moved=np.zeros(len(y),bool);prior=np.zeros(len(y),bool);strong=champ[:len(y)]>=.5
        r=results[scope]
        for i in range(5):
            tag=f'{prefix}{i}';t,q=get_rows(tag)
            base=references(tag,ids,y,m.mean(0))['four_model' if prefix=='alt' else 'scored']
            prior[q]=base>=.5
            odds=[]
            for j,bank in enumerate(r['folds'][tag]['banks']):
                p=OUT/f'{tag}_bank{j}.npz'
                assert sha256(p)==bank['sha256']
                with np.load(p) as z:
                    np.testing.assert_array_equal(z['ids'],ids[q]);np.testing.assert_array_equal(z['labels'],y[z['s']])
                    assert not np.intersect1d(ids[z['s']].astype('U4'),ids[q].astype('U4')).size
                    odds.append(raw_odds(z['p']))
                peak.append(bank['peak_process_rss'])
                errors.extend(bank[a]['query_order_error'] for a in ('raw','real','sham'))
                transformed.extend(bank[a]['first_15_preprocessed_maxdiff'] for a in ('raw','real','sham'))
            actual=np.sqrt(odds[0]*odds[1])
            posterior=raw_odds(champ[q])*np.power(actual[1]/actual[0],.25)
            moved[q]=posterior>=1.
            win=(moved[q]==y[q])&(strong[q]!=y[q])
            lose=(moved[q]!=y[q])&(strong[q]==y[q])
            original=r['folds'][tag]['metrics']['champion']['real_minus_raw']
            assert (int(win.sum()),int(lose.sum()))==(original['repaired'],original['harmed'])
        change=moved!=strong
        tree=prior!=strong
        def counts(selected):
            mask2=mask&selected
            return {'rows':int(mask2.sum()),'tabicl_repairs':int((mask2&change&(moved==y)).sum()),
                    'tabicl_harms':int((mask2&change&(moved!=y)).sum())}
        changes[scope]={'previous_tree_changed':counts(tree),'previous_tree_unchanged':counts(~tree)}
    with np.load(OUT/'full_ensemble.npz') as z:
        oo=np.sqrt(np.prod(raw_odds(z['v']),axis=0))
        p=probability(raw_odds(z['strong'])*np.power(oo[1]/oo[0],.25))
        np.testing.assert_allclose(p,z['p'],rtol=0,atol=3e-15)
        np.testing.assert_array_equal(p>=.5,decisions(OUT/'full_replay.csv',z['ids']))
        if results['eligible']:
            before,after=probability(oo[0]),probability(oo[1])
            projected=replay(z['strong'],before,after,.25,1e-7)
            np.testing.assert_allclose(p,projected,rtol=0,atol=3e-15)
            np.testing.assert_array_equal(p>=.5,projected>=.5)
            freeze(z['ids'],z['strong'],before,after,projected,
                   {'parent':'59446939','protocol_sha256':results['protocol'],'research':'reports/tabicl_partner_fields_d06/results.json',
                    'original_full_sha256':holder['manifest']['sha256'],'selection':'fixed 1/4 real versus same-context raw TabICL log odds over scored partner model'},
                   version='rank_first_tabicl_partner_fields',weight=.25,clip=1e-7)
    audit=dict(rebased_tree_overlap=changes,max_shared_coordinate_difference=max(transformed),max_public_reverse_replay_error=max(errors),
               largest_held_process_rss=max(peak),candidate=results['eligible'])
    (REPORT/'review.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)
if __name__=='__main__':main()
