"""Track the coverage and overlap of complete-model objections, including originally correct bookings."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from compare_local_manifest_contexts_d01 import OUT as CONTEXT,TAGS
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from reconstruct_joint_manifest_marks_d01 import OUT as RECORD
from replicate_hard_weights_on_catboost_d01 import OUT as CAT, TAGS as TREE_TAGS
from route_by_observed_berth_support_d01 import OUT as GEO

OUT = ART/'dec01_inventory_support_model_disagreements'
REPORT = ROOT/'reports/nov23_matched_learning_curve/inventory_support_model_disagreements_d01.json'


def run():
    ids,y,b,known,later,_,_ = load()
    n=len(y)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        original=a['new']
    df=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,df.PassengerId)
    fee=df[FEES].gt(0).to_numpy()
    r=fee[:,[1,2]].any(1)
    p=fee[:,[0,3,4]].any(1)
    cases=dict(all=np.ones(len(ids),bool),previous=original,zero=original&~r&~p&b,mixed=original&r&p&~b)
    def read(folder,tags,field):
        votes=[]
        for t in tags:
            with np.load(folder/f'{t}.npz') as a:
                np.testing.assert_array_equal(a['ids'],ids)
                np.testing.assert_array_equal(a['y'],y)
                votes.append(field(a)!=b)
        return np.stack(votes).sum(0)>=2
    checks=dict(local_tabicl=read(CONTEXT,TAGS,lambda a:a['p'][:,1]>=.5),
                position_neural=read(GEO,TAGS,lambda a:a['votes'][:,4]),
                weighted_categorical=read(CAT,TREE_TAGS,lambda a:a['scores'][:,1]>=0),
                weighted_leaf=read(CAT,TREE_TAGS,lambda a:a['leaf'][:,1]>=0),
                joint_berth_record=read(RECORD,['d01-jmark-77317','d01-jmark-62927','contiguous'],lambda a:a['location'][:,3]>=0))
    wrong=y!=b[:n]
    def score(action):
        return {k:dict(**count(action[:n],known&m[:n],wrong),later=count(action[:n],later&m[:n],wrong),
                       test=int((action[n:]&m[n:]).sum())) for k,m in cases.items()}
    flags=np.stack(list(checks.values()),axis=1)
    degree=flags.sum(1)
    unseen=original&(degree==0)
    groups=df.PassengerId.str[:4].to_numpy(str)
    remaining=score(unseen)
    old=score(original)['previous']
    any_vote=score(degree>=1)['previous']
    for key in ('fixed','harmed','test'):
        assert remaining['previous'][key]+any_vote[key]==old[key]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,previous=original,unreached=unseen,
                        votes=flags,names=np.array(list(checks)))
    REPORT.write_text(json.dumps(dict(individual={k:score(v) for k,v in checks.items()},
        exclusive={k:score(v&(degree==1)) for k,v in checks.items()},
        votes={str(i):score(degree>=i) for i in range(1,len(checks)+1)},unreached=remaining,
        unreached_test_bookings=len(np.unique(groups[n:][unseen[n:]])),
        method='Each source contributes a single vote only if a complete model disagrees with the fifth scored '
        'parent in at least two of three whole-booking fits. Leafwise and categorical boosting share a '
        'weighting procedure. Counts for the unreached area are original errors/correct controls, not '
        'proposed edits. The union measures retrospective opportunity, not deployable accuracy.'),indent=2)+'\n')
    print(any_vote,score(degree>=2)['previous'],remaining,flush=True)


if __name__=='__main__':
    run()
