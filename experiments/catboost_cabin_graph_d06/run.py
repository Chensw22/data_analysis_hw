"""Fit native CatBoost graph pools on observed cabin neighbors with booking-held labels."""

from pathlib import Path
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_cabin_graph_d06.graph import construct, induced
from experiments.catboost_single_missing_d03.run import SETTINGS, CATEGORIES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from neighboring_cabin_manifest_n29 import neighborhood

OUT = ROOT / 'artifacts/catboost_cabin_graph_d06'
REPORT = ROOT / 'reports' / OUT.name
ARMS = ('raw', 'manual', 'backbone', 'real', 'sham', 'induced')
SOURCE = Path(__file__).resolve()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


class Tables:
    def __init__(self, x, groups, ids):
        self.groups = groups
        self.ids = ids
        self.edges, self.audit = construct(x, groups)
        for col in CATEGORIES:
            x[col] = x[col].fillna('?').astype(str)
        self.names = x.columns.tolist()
        self.cats = [c for c in self.names if c in CATEGORIES]
        self.rows = x.to_numpy(dtype=object).tolist()
        roster = pd.concat([pd.read_csv(ROOT/'data/official'/f'{part}.csv',
                            usecols=['PassengerId','Age','CryoSleep','HomePlanet','Cabin',
                                     'RoomService','FoodCourt','ShoppingMall','Spa','VRDeck'])
                            for part in ('train','test')],ignore_index=True)
        np.testing.assert_array_equal(roster.PassengerId, ids)
        manual = neighborhood(roster, shuffle=False)
        assert manual.shape == (len(x), 56)
        self.manual_names = self.names + [f'old_window_{i}' for i in range(manual.shape[1])]
        self.manual = np.column_stack([x.to_numpy(dtype=object),manual]).tolist()
        self.query = {key:self.pool(key) for key in self.edges}
        names = self.query['real'].get_feature_names()
        assert len(names) == len(self.names) + 3 * (len(self.names)-len(self.cats))
        self.audit['native_columns'] = names
        self.recipe = [sha256(p) for p in [REPORT/'protocol.json', ROOT/'neighboring_cabin_manifest_n29.py', SOURCE, SOURCE.with_name('graph.py')]]

    def pool(self, name, label=None, rows=None):
        arr = self.manual if name=='manual' else self.rows
        names = self.manual_names if name=='manual' else self.names
        edges = self.edges.get('real' if name=='induced' else name)
        if rows is not None:
            arr = [arr[i] for i in rows]
            if edges is not None:
                edges = induced(edges, rows, len(self.ids))
        return Pool(arr, label=label, graph=None if edges is None else edges.tolist(),
                    feature_names=names, cat_features=self.cats, thread_count=1)

    def fit_fold(self, tag, y):
        t, q = get_rows(tag)
        assert np.intersect1d(self.groups[t],self.groups[q]).size==0
        t = t[np.argsort(self.ids[t],kind='stable')]
        packet = OUT/f'{tag}.npz'
        if not packet.exists():
            masked = np.zeros(len(self.ids), dtype=int)
            masked[t] = y[t]
            p = []
            for arm in ARMS:
                if arm in self.query:
                    train = self.pool(arm, masked).slice(t.tolist())
                    query = self.query[arm].slice(q.tolist())
                else:
                    train = self.pool(arm, y[t], t)
                    query = self.pool(arm, rows=q)
                np.testing.assert_array_equal(train.get_label().astype(int), y[t])
                assert not query.has_label()
                train.set_group_id(self.groups[t].tolist())
                model = CatBoostClassifier(**(SETTINGS | dict(thread_count=1)))
                model.fit(train)
                probabilities = model.predict_proba(query,thread_count=1)[:,1]
                if tag=='fold4' and arm=='real':
                    np.testing.assert_array_equal(probabilities, model.predict_proba(self.query[arm],thread_count=1)[q,1])
                assert np.isfinite(probabilities).all() and ((probabilities>0)&(probabilities<1)).all()
                p.append(probabilities)
                del model, train, query
            temp = packet.with_suffix('.tmp.npz')
            np.savez_compressed(temp,t=t,q=q,train_ids=self.ids[t],ids=self.ids[q],labels=y[t],p=np.stack(p),
                                arms=ARMS,recipe=self.recipe)
            temp.replace(packet)
        with np.load(packet) as z:
            for key,value in (('t',t),('q',q),('train_ids',self.ids[t]),('ids',self.ids[q]),('labels',y[t]),('arms',ARMS),('recipe',self.recipe)):
                np.testing.assert_array_equal(z[key],value)
            probs = dict(zip(ARMS,z['p'],strict=True))
        e = self.edges['real']
        edge_q = np.isin(e[:,0],q)
        in_q = np.isin(e[:,1],q)
        details = dict(packet=sha256(packet),held=len(q),train=len(t),directed_query_edges=int(edge_q.sum()),
                       query_to_query_edges=int((edge_q&in_q).sum()),
                       query_read_external_neighbors=len(np.unique(e[edge_q&~in_q,0])),
                       query_read_train_neighbors=len(np.unique(e[edge_q&np.isin(e[:,1],t),0])))
        return q, probs, details


def rows_metrics(y, p, ref):
    def metric(a,b):
        return dict(native=comparison(y,p[a],p[b]), transfer=comparison(y,ref,replay(ref,p[a],p[b],.25,1e-7)))
    return {f'{b}_vs_{a}':metric(a,b) for a,b in (
        ('backbone','real'),('backbone','sham'),('raw','backbone'),('raw','real'),('raw','manual'),
        ('manual','real'),('real','induced'),('raw','induced'))}


def main():
    ids, y, members, known, late = load_members()
    x, labels, groups, order = load_manifest()
    np.testing.assert_array_equal(ids,order)
    np.testing.assert_array_equal(y,labels)
    tables = Tables(x,groups,ids)
    write(REPORT/'geometry.json',tables.audit)
    center=members.mean(0)
    result=dict(protocol=sha256(REPORT/'protocol.json'),probe=sha256(REPORT/'probe.json'),
                geometry=sha256(REPORT/'geometry.json'))
    for prefix, mask in (('fold',known),('alt',np.ones_like(known))):
        prob={key:np.full(len(y),np.nan) for key in ARMS}
        baseline=np.full(len(y),np.nan)
        by_fold={}
        for k in (4,0,1,2,3):
            tag=f'{prefix}{k}'
            q, outputs, info=tables.fit_fold(tag,y)
            assert np.isnan(baseline[q]).all()
            ref=references(tag,ids,y,center)['four_model'] if prefix=='alt' else center[q]
            baseline[q]=ref
            for arm in ARMS:
                prob[arm][q]=outputs[arm]
            info['comparisons']=rows_metrics(y[q],outputs,ref)
            by_fold[tag]=info
            print(tag,[(a,info['comparisons'][a]['transfer']['net']) for a in ('real_vs_backbone','sham_vs_backbone')],flush=True)
        np.testing.assert_array_equal(np.isfinite(baseline),mask)
        scores={}
        for key,m in (('overall',mask),('later',late)):
            scores[key]=rows_metrics(y[m],{a:p[m] for a,p in prob.items()},baseline[m])
        result[prefix]=dict(folds=by_fold,**scores)
        write(REPORT/f'{prefix}.json',result[prefix])
    def good(prefix):
        s=result[prefix]['overall']
        return s['real_vs_backbone']['transfer']['net']>max(0,s['sham_vs_backbone']['transfer']['net'])
    nh=result['fold']['overall']['real_vs_backbone']['native']
    result['eligible']=good('fold') and good('alt') and result['fold']['later']['real_vs_backbone']['transfer']['net']>=0 and (nh['net']>0 or nh['after_log_loss']<nh['before_log_loss'])
    if result['eligible']:
        q,p,info=tables.fit_fold('full',y)
        score=replay(center[q],p['backbone'],p['real'],.25,1e-7)
        contest_ids=pd.read_csv(ROOT/'data/official/test.csv',usecols=['PassengerId']).PassengerId
        np.testing.assert_array_equal(ids[q],contest_ids)
        assert len(q)==4277
        csv=pd.DataFrame(dict(PassengerId=ids[q],Transported=score>=.5)).to_csv(index=False)
        digest=hashlib.sha256(csv.encode()).hexdigest()
        identical=[str(z.relative_to(ROOT)) for z in (ROOT/'artifacts').glob('*/submission.csv') if sha256(z)==digest]
        result['final']=dict(geometry=info,digest=digest,already_exported=identical)
        if not identical:
            freeze(ids[q],center[q],p['backbone'],p['real'],score,result,
                   version='rank_first_catboost_cabin_graph',weight=.25)
    write(REPORT/'results.json',result)
    print('eligible',result['eligible'],flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        main()
