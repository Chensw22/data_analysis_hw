"""Freeze reproducible December 11 candidates and enforce the ten-upload batch."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from kaggle_workflow import sha256, validate_submission

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / 'reports/online_iteration_d11'


def odds(p):
    return logit(np.clip(p, 1e-7, 1-1e-7))


def replay(packet):
    parent = packet['parent']
    delta = float(packet['weight']) * (odds(packet['new'])-odds(packet['old']))
    if str(packet['recipe']) == 'four_members':
        members = packet['members']
        revised = expit(odds(members)+delta).mean(axis=0)
        return expit(odds(revised)+odds(parent)-odds(members.mean(axis=0)))
    if str(packet['recipe']) == 'increment':
        return expit(odds(parent)+delta)
    raise ValueError(packet['recipe'])


def freeze(name, packet, evidence, batch='d11'):
    assert re.fullmatch(r'[a-z0-9_]+', name)
    assert re.fullmatch(r'd[0-9]+', batch)
    version = batch+'_'+name
    proposal = 'proposal_'+version
    dest, report = ROOT/'artifacts'/proposal, ROOT/'reports'/proposal
    dest.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    scores = replay(packet)
    assert scores.shape == (4277,) and np.isfinite(scores).all()
    np.testing.assert_array_equal(packet['ids'], pd.read_csv(ROOT/'data/official/test.csv').PassengerId)
    path = dest/'prediction_packet.npz'
    if not path.exists():
        np.savez_compressed(path, **packet)
    with np.load(path) as saved:
        restored = replay(saved)
        np.testing.assert_array_equal(saved['ids'], packet['ids'])
    np.testing.assert_array_equal(restored, scores)
    csv = dest/'submission.csv'
    pd.DataFrame(dict(PassengerId=packet['ids'], Transported=scores>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=packet['ids'], probability=scores, reload_probability=restored)).to_csv(
        dest/'test_probabilities.csv', index=False)
    manifest = dict(**validate_submission(csv, ROOT/'data/official/test.csv'), version=version,
                    model_sha256=sha256(path), training_rows=8693, reload_difference=0,
                    changed=int(np.sum((scores>=.5)!=(packet['parent']>=.5))))
    selection = dict(version=version, authorization=f'reports/online_iteration_{batch}/authorization.json',
                     recipe=str(packet['recipe']), weight=float(packet['weight']), **evidence)
    for folder in (dest, report):
        for stem, data in [('manifest',manifest), ('selection',selection)]:
            (folder/f'{stem}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(proposal=proposal, **manifest), indent=2), flush=True)
    return proposal


def submit(name, batch='d11', *, notify_before=True):
    from submit_committed_export import submit as upload
    assert re.fullmatch(r'd[0-9]+', batch)
    assert re.fullmatch(r'proposal_'+batch+r'_[a-z0-9_]+', name)
    report = ROOT/'reports'/f'online_iteration_{batch}'
    attempts = report/'attempts'
    attempts.mkdir(exist_ok=True)
    with (ROOT/'artifacts'/f'{batch}_batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = list(attempts.glob('*.json'))
        maximum = json.loads((report/'authorization.json').read_text())['maximum_new_submissions']
        if len(used) >= maximum or (attempts/f'{name}.json').exists():
            raise ValueError('Batch budget exhausted or attempt already reserved; reconcile before retry.')
        digest = sha256(ROOT/'artifacts'/name/'submission.csv')
        for receipt in (ROOT/'reports').glob('*/online_attempts/*.json'):
            if json.loads(receipt.read_text()).get('file_sha256') == digest:
                raise ValueError('Already submitted CSV: '+str(receipt))
        record = dict(proposal=name, started_at=datetime.now(timezone.utc).isoformat(),
                      state='reserved', batch_number=len(used)+1,
                      sha256=digest)
        path = attempts/f'{name}.json'
        path.write_text(json.dumps(record,indent=2)+'\n')
        notice = 'on run argv\n display notification (item 1 of argv) with title "Spaceship Titanic"\nend run'
        if notify_before:
            subprocess.run(['osascript','-e',notice,f'按今日授权提交第 {len(used)+1}/10 份：{name}'],check=False)
        upload(name, 'prediction_packet.npz')
        receipts = list((ROOT/'reports'/name/'online_attempts').glob('*.json'))
        assert len(receipts) == 1
        record.update(state='complete', receipt=str(receipts[0].relative_to(ROOT)),
                      evaluation=json.loads(receipts[0].read_text())['evaluation'])
        path.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record,indent=2),flush=True)


def snapshot(batch='d11'):
    assert re.fullmatch(r'd[0-9]+', batch)
    report = ROOT/'reports'/f'online_iteration_{batch}'
    from kaggle.api.kaggle_api_extended import KaggleApi
    from rank_first_status import read_kaggle, scored_history, COMPETITION
    api=KaggleApi();api.authenticate()
    card=next(c for c in read_kaggle(api.competitions_list, search=COMPETITION).competitions
              if c.url==f'https://www.kaggle.com/competitions/{COMPETITION}')
    history=scored_history(api)
    leaders=read_kaggle(api.competition_leaderboard_view,COMPETITION,page_size=15)
    records=sorted([json.loads(p.read_text()) for p in (report/'attempts').glob('*.json')],
                 key=lambda record:record['batch_number'])
    verified={}
    for record in records:
        if record['state']=='complete':
            reference=record['evaluation']['Submission Ref']
            assert history[reference]==float(record['evaluation']['Public Score'])
            verified[reference]=history[reference]
    result=dict(observed_at=datetime.now(timezone.utc).isoformat(),competition=COMPETITION,
                rank=card.user_rank,teams=card.team_count,best=max(history.values()),total_scored=len(history),
                limits=json.loads(str(read_kaggle(api.competition_get_submission_limits,COMPETITION))),
                leaders=[dict(rank=i+1,team=r.team_name,score=float(r.score)) for i,r in enumerate(leaders)],
                batch_attempts=records,official_batch_scores=verified)
    (report/'after.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['submit','status'])
    parser.add_argument('proposal',nargs='?')
    args=parser.parse_args()
    if args.action=='submit':
        submit(args.proposal)
    else:
        snapshot()
