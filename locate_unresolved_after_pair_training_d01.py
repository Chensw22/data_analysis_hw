"""Track whole-population repair coverage after outcome pairing and class-dependent service modeling."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from calibrate_contextual_reversals_d01 import OUT as REVERSAL
from five_scored_releases_d01 import load
from joint_service_opportunity_d01 import OUT as SERVICE
from overlap_manifest_error_repairs_d01 import OUT as PREVIOUS
from rank_local_opposite_passengers_d01 import OUT as PAIR
from select_neighbours_before_outcomes_d01 import OUT as GRAPH

OUT = ART/'dec01_locate_unresolved_after_pair_training'
REPORT = ROOT/'reports/nov23_matched_learning_curve/locate_unresolved_after_pair_training_d01.json'


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        before = a['uncovered']
    def load_vote(folder,tags,fn):
        parts = []
        for tag in tags:
            with np.load(folder/f'{tag}.npz') as a:
                np.testing.assert_array_equal(a['ids'],ids)
                np.testing.assert_array_equal(a['y'],y)
                parts.append(fn(a['scores']))
        return np.stack(parts).sum(0)>=2
    rank_tags = ['d01-near-15233','d01-near-88721','contiguous']
    service_tags = ['d01-service-31391','d01-service-74113','contiguous']
    objections = dict(outcome_selected_pairs=load_vote(PAIR,rank_tags,lambda s:(s[:,1]>=0)!=parent),
                      label_blind_graph=load_vote(GRAPH,rank_tags,lambda s:(s[:,0]>=0)!=parent),
                      joint_service=load_vote(SERVICE,service_tags,lambda s:(s[:,4]>=0)!=parent))
    with np.load(REVERSAL/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['parent'],parent)
        objections['context_reversal_risk']=a['real']
    flags = np.stack(list(objections.values()),axis=1)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    fees = f[FEES].gt(0).to_numpy()
    zero = ~fees.any(1)&parent
    mixed = fees[:,[1,2]].any(1)&fees[:,[0,3,4]].any(1)&~parent
    scopes = dict(all=np.ones(len(ids),bool),previous=before,zero=before&zero,mixed=before&mixed)
    wrong = y!=parent[:n]
    def summary(v):
        return {k:dict(**count(v[:n],known&m[:n],wrong),later=count(v[:n],later&m[:n],wrong),
                       test=int((v[n:]&m[n:]).sum())) for k,m in scopes.items()}
    total = flags.sum(1)
    plans = {f'at_least_{i}':summary(total>=i) for i in range(1,5)}
    unseen = before & (total==0)
    old_count = summary(before)['previous']
    rest_count = summary(unseen)['previous']
    for col in ('fixed','harmed','test'):
        assert old_count[col] == rest_count[col] + plans['at_least_1']['previous'][col]
    masks = {key:summary(v) for key,v in objections.items()}
    pairs = {f'{a}+{b}':summary(objections[a]&objections[b]) for i,a in enumerate(objections) for b in list(objections)[i+1:]}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,former=before,new=unseen,
                        names=np.array(list(objections)),flags=flags)
    REPORT.write_text(json.dumps(dict(individual=masks,votes=plans,pairs=pairs,no_new_objections=summary(unseen),
           interpretation='All counts compare the same frozen fifth leader on recorded labels. For no_new_objections '
           'the fixed and harmed columns count remaining errors and correct controls. Graph and rank are related. '
           'The coverage union is retrospective, not a decision to invert every indicated passenger.'),indent=2)+'\n')
    print(plans['at_least_1']['previous'],plans['at_least_2']['previous'],summary(unseen),flush=True)


if __name__=='__main__':
    run()
