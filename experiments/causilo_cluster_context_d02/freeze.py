"""Refit the six query-conditioned Causilo contexts on the full official train file."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02.run import distances, SEED, LIMIT, K, RELEASE, CausiloClassifier
from run import load_manifest, model_factory
from kaggle_workflow import sha256, validate_submission
from scored_causilo_incumbent import load

VERSION = 'rank_first_cluster_context'
NAME = 'proposal_' + VERSION
DEST = ROOT / 'artifacts' / NAME
REPORT = ROOT / 'reports' / NAME
PACKET = DEST / 'prediction_packet.npz'
LOCAL = ROOT / 'reports/causilo_cluster_context_d02/results.json'
PARENT = ROOT / 'artifacts/proposal_rank_first_causilo_incumbent'
CLIP = 1.e-7


def replay(parent, original, conditional):
    def odds(p):
        return logit(np.clip(p, CLIP, 1. - CLIP))
    return expit(odds(parent) + .5 * (odds(conditional) - odds(original)))


def predict():
    x, y, group, ids = load_manifest()
    n = len(y)
    train = np.arange(n)
    query = np.arange(n, len(ids))
    assert (n, len(query), x.shape[1]) == (8693, 4277, 15)
    assert not np.isin(group[train], group[query]).any()
    parent_ids, labels, parent_all, _, _ = load()
    np.testing.assert_array_equal(ids, parent_ids)
    np.testing.assert_array_equal(labels, y)
    parent = parent_all[n:]
    np.testing.assert_array_equal(ids[n:], pd.read_csv(ROOT/'data/official/sample_submission.csv').PassengerId)

    # Preserve the original light baseline exactly, including the native 2048-row sampling path.
    start = time.monotonic()
    baseline = model_factory('causilo')()
    baseline.fit(x.iloc[train], y[train])
    ordinary = baseline.predict_proba(x.iloc[query])[:, 1]
    del baseline
    print(f'Fresh original full-roster light inference: {time.monotonic()-start:.1f}s', flush=True)

    d, assignment = distances(x, train, query)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = CausiloClassifier(checkpoint_path=RELEASE/'model.safetensors', device=device, random_state=SEED,
                              mode='light', max_context=LIMIT, use_kv_cache=True)
    selected_rows = np.empty((K, LIMIT), dtype=np.int64)
    conditional = np.full(len(query),np.nan)
    for c in range(K):
        start = time.monotonic()
        selected_rows[c] = np.sort(train[np.argsort(d[:, c],kind='stable')[:LIMIT]])
        where = np.flatnonzero(assignment == c)
        assert not np.isin(group[selected_rows[c]],group[query[where]]).any()
        if len(where):
            model.fit(x.iloc[selected_rows[c]], y[selected_rows[c]])
            for take in np.array_split(where, (len(where)+95)//96):
                conditional[take] = model.predict_proba(x.iloc[query[take]])[:, 1]
        print(f'Fresh center {c}: {len(where)} test passengers, {time.monotonic()-start:.1f}s', flush=True)
    for array in (parent,ordinary,conditional):
        assert np.isfinite(array).all() and ((array>=0)&(array<=1)).all()
    np.savez_compressed(PACKET, ids=ids[n:], parent=parent, original=ordinary, conditional=conditional,
                        full_train_ids=ids[:n], context_train_indices=selected_rows, query_cluster=assignment,
                        device=np.array(device), weight=.5, clip=CLIP)
    return replay(parent, ordinary, conditional)


def verify(expected=None):
    with np.load(PACKET) as packet:
        ids = packet['ids']
        parent = packet['parent']
        assert packet['weight'].item()==.5 and packet['clip'].item()==CLIP
        device=packet['device'].item()
        rows=packet['context_train_indices']
        assert rows.shape==(K,LIMIT) and all(np.array_equal(np.unique(row),row) for row in rows)
        assert rows.min()>=0 and rows.max()<8693
        np.testing.assert_array_equal(packet['full_train_ids'],pd.read_csv(ROOT/'data/official/train.csv',usecols=['PassengerId']).PassengerId)
        np.testing.assert_array_equal(ids,pd.read_csv(ROOT/'data/official/test.csv',usecols=['PassengerId']).PassengerId)
        counts=np.bincount(packet['query_cluster'],minlength=K).tolist()
        p=replay(parent,packet['original'],packet['conditional'])
    sources,_,all_parent,_,_=load()
    np.testing.assert_array_equal(ids,sources[-len(ids):])
    np.testing.assert_array_equal(parent,all_parent[-len(ids):])
    if expected is not None:
        np.testing.assert_array_equal(expected,p)
    data = pd.DataFrame({'PassengerId':ids,'Transported':p>=.5})
    csv=DEST/'submission.csv'
    if csv.exists():
        pd.testing.assert_frame_equal(data,pd.read_csv(csv),check_dtype=False)
    else:
        data.to_csv(csv,index=False)
    probabilities=DEST/'test_probabilities.csv'
    if not probabilities.exists():
        pd.DataFrame(dict(PassengerId=ids,probability=p,reload_probability=p)).to_csv(probabilities,index=False)
    read=pd.read_csv(probabilities,float_precision='round_trip')
    np.testing.assert_array_equal(read.PassengerId,ids)
    np.testing.assert_array_equal(read.probability,p)
    np.testing.assert_array_equal(read.reload_probability,p)
    checked=validate_submission(csv,ROOT/'data/official/test.csv')
    assert checked['valid']
    previous=parent>=.5
    validation=json.loads(LOCAL.read_text())
    assert validation['status']=='complete' and validation['evaluated']['known']['half_delta_vs_59254610']['net']==21
    sources=[ROOT/'data/official/train.csv',ROOT/'data/official/test.csv',ROOT/'data/official/sample_submission.csv',
             Path(__file__),Path(__file__).with_name('run.py'),ROOT/'experiments/lightpfn_d02/run.py',
             LOCAL,RELEASE/'model.safetensors',PARENT/'prediction_packet.npz',PARENT/'submission.csv']
    manifest=dict(**checked,version=VERSION,changed=int(np.sum(previous!=data.Transported)),training_rows=8693,
                  model_sha256=sha256(PACKET),reload_difference=0,source_sha256={str(s.relative_to(ROOT)):sha256(s) for s in sources},
                  parent_submission_ref='59254610')
    selection=dict(version=VERSION,weight=.5,clip=CLIP,raw_columns=15,seed=SEED,clusters=K,max_context=LIMIT,
                   ordinary_device='cpu',conditional_device=device,test_cluster_sizes=counts,
                   false_to_true=int((~previous&(p>=.5)).sum()),true_to_false=int((previous&(p<.5)).sum()),
                   validation=validation['evaluated'],validation_by_fold={i:q['half_delta_vs_59254610'] for i,q in validation['folds'].items()},
                   method='All 8693 official training rows refit preprocessing, clustering and the ordinary light baseline. '
                          'Six cluster-specific contexts use the nearest 2048 training passengers to each center. '
                          'Full-fit ordinary/conditioned probabilities from these seven fresh fits are applied to the scored full-fit parent probability.')
    for folder in (DEST,REPORT):
        for filename,value in (('manifest.json',manifest),('selection.json',selection)):
            target=folder/filename
            if target.exists():
                assert value==json.loads(target.read_text()),target
            else:
                target.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(csv=manifest['sha256'],packet=manifest['model_sha256'],changed=manifest['changed'],
                          false_to_true=selection['false_to_true'],true_to_false=selection['true_to_false'],
                          cluster_sizes=counts)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    with threadpool_limits(3):
        if args.verify_only or PACKET.exists():
            verify()
        else:
            verify(predict())
