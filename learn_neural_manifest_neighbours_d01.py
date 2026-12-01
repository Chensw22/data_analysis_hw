"""Train locally contrastive passenger embeddings for complete-record shared errors."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/dec01_learn_neural_manifest_neighbours'
REPORT = ROOT/'reports/nov23_matched_learning_curve/learn_neural_manifest_neighbours_d01.json'
TAGS = ('neural-near-63419','neural-near-12289','contiguous')
ARMS = ('plain','local_contrast','random_contrast')


def select_pairs(x,y,g,train,seed):
    from sklearn.neighbors import NearestNeighbors
    count = min(64,len(train))
    ref = x[train]
    _,matches = NearestNeighbors(n_neighbors=count,n_jobs=1).fit(ref).kneighbors(ref)
    pairs = np.full((len(train),2,4),-1)
    options = []
    # Determine vicinity without using outcome labels, while removing own orders.
    for i,choices in enumerate(matches):
        options.append(choices[g[train[choices]]!=g[train[i]]])
    for i,available in enumerate(options):
        for cls,choice in enumerate((y[train[i]] == y[train[available]], y[train[i]] != y[train[available]])):
            selected = available[choice][:4]
            if len(selected):
                pairs[i,cls] = np.resize(selected,4)
    rng = np.random.default_rng(seed)
    random = pairs.copy()
    for i in range(len(train)):
        comparable = np.flatnonzero(g[train]!=g[train[i]])
        for j in range(2):
            if pairs[i,j,0] >= 0:
                take = comparable[(y[train[comparable]]==y[train[i]]) == (j==0)]
                random[i,j] = rng.choice(take,4,replace=True)
    assert np.all((pairs[:,0,0] >= 0) | (pairs[:,1,0] >= 0))
    return pairs,random


def predict_memory(embedding,rows,query,g,y):
    # One reference per distinct booking. Finding the first occurrence in
    # sorted distance is equivalent to the nearest member of that booking.
    output = np.empty(len(query))
    assert not np.isin(g[rows],g[query]).any()
    for start in range(0,len(query),256):
        batch=query[start:start+256]
        distance=1-embedding[batch]@embedding[rows].T
        smallest=np.argpartition(distance,48,axis=1)[:,:48]
        nearest=np.take_along_axis(smallest,np.argsort(np.take_along_axis(distance,smallest,axis=1),axis=1),axis=1)
        for i,indices in enumerate(nearest):
            _,active=np.unique(g[rows[indices]],return_index=True)
            distinct=indices[np.sort(active)[:12]]
            delta=distance[i,distinct]-distance[i,distinct[0]]
            weight=np.exp(-delta/max(.025,delta[-1]))
            output[start+i]=weight@y[rows[distinct]]/weight.sum()
    return output


def worker(design):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    with np.load(design) as z:
        ids,y,raw,g,folds,early=[z[k] for k in ('ids','y','x','group','folds','early')]
        tags=z['tags']
    n=len(y)
    for tag,fold in zip(tags,folds,strict=True):
        output=np.full((len(ids),3,3),np.nan)
        for k in range(4):
            train=np.flatnonzero(early & (fold[:n]!=k))
            query=np.flatnonzero(fold==k)
            assert not np.isin(g[train],g[query]).any()
            normal=((raw-raw[train].mean(0))/np.maximum(raw[train].std(0),.15)).clip(-5,5)
            local,control=select_pairs(normal/np.sqrt(normal.shape[1]),y,g,train,14861+k)
            inputs=torch.tensor(normal,dtype=torch.float32)
            fit_x=inputs[train]
            labels=torch.tensor(y[train],dtype=torch.float32)
            for i,mode in enumerate(ARMS):
                rng=np.random.default_rng(67139+k)
                torch.manual_seed(81787+k)
                encoder=nn.Sequential(nn.Linear(raw.shape[1],80),nn.LayerNorm(80),nn.SiLU(),
                                      nn.Linear(80,32),nn.LayerNorm(32))
                head=nn.Linear(32,1)
                model=nn.ModuleList([encoder,head])
                opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.02)
                options = local if mode=='local_contrast' else control
                probabilities=[]
                for epoch in range(20):
                    for batch in np.array_split(rng.permutation(len(train)),int(np.ceil(len(train)/256))):
                        col=rng.integers(0,4,(len(batch),2))
                        pairs=options[batch[:,None],np.arange(2)[None,:],col]
                        z=encoder(fit_x[batch])
                        loss=F.binary_cross_entropy_with_logits(head(z)[:,0],labels[batch])
                        if mode!='plain':
                            anchors=F.normalize(z,dim=1)
                            pair_vectors=F.normalize(encoder(fit_x[pairs.clip(0).ravel()]),dim=1).reshape(len(batch),2,-1)
                            distance=1-(anchors[:,None,:]*pair_vectors).sum(2)
                            penalty=torch.stack([distance[:,0],(0.9-distance[:,1]).clamp_min(0)],dim=1)
                            available=torch.from_numpy(pairs>=0)
                            loss=loss+.35*penalty[available].mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    if epoch in (13,16,19):
                        with torch.no_grad():
                            embedding=encoder(inputs)
                            direct=head(embedding[query])[:,0].sigmoid().numpy()
                            normalized=F.normalize(embedding,dim=1).numpy()
                            memory=predict_memory(normalized,train,query,g,y)
                        probabilities.append(np.c_[direct,memory,.65*direct+.35*memory])
                output[query,i]=np.mean(probabilities,axis=0)
        assert np.isfinite(output).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,p=output)
        print(tag,flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import count
    from blind_neural_kernel_benchmark_d01 import allocation
    from complete_joint_manifest_fields_d01 import manifest
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load
    ids,y,b,known,later,same,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    folds=[group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4) for tag in TAGS]
    raw,_=manifest(frame)
    complete=np.isfinite(raw).all(1)
    x=np.column_stack(matrices(frame))
    OUT.mkdir(exist_ok=True)
    design=OUT/'design.npz'
    np.savez_compressed(design,ids=ids,y=y,x=x,group=group,early=early,folds=np.stack(folds),tags=TAGS)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker',str(design)],check=True)
    wrong=y!=b[:n]
    def count_edits(flag):
        areas=dict(all=known,common=known&same[:n],persistent=known&quiet[:n],
                   persistent_complete=known&quiet[:n]&complete[:n],later=known&later)
        return {key:count(flag[:n],scope,wrong) for key,scope in areas.items()} | {'test':int(flag[n:].sum())}
    results={}
    masks=[]
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as z:
            np.testing.assert_array_equal(ids,z['ids'])
            p=z['p']
        plain,local,fake=((p[:,:,2]>=.5)!=b[:,None]).T
        rules=dict(native=complete&local,native_new=complete&local&~plain,
                   distance_specific=complete&local&~plain&~fake,
                   both_readouts=complete&local&~plain&((p[:,1,0]>=.5)!=b)&((p[:,1,1]>=.5)!=b))
        masks.append(rules)
        results[tag]=dict(correct=((p[:n][known]>=.5)==y[known,None,None]).sum(0).tolist(),
                          actions={key:count_edits(mask) for key,mask in rules.items()})
    stable={name:np.stack([m[name] for m in masks]).sum(0)>=2 for name in masks[0]}
    results['repeated']={name:count_edits(flag) for name,flag in stable.items()}
    results['eligible_complete']=count_edits(complete)
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=b,**stable)
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,
        columns=['direct','neighbour','blend'],results=results,method=
        'Compare identical neural classifiers with no pair loss, supervised contrast among 64 nearest '
        'training records chosen without outcomes, and a control with random cross-booking pairs of the '
        'same class relationship. Average classifier probabilities with the labels of the '
        '12 closest distinct orders in the normalized embedding. Query and all reserved late bookings '
        'are omitted from training and the reference memory. Proposed edits target complete records.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='worker':
        worker(Path(sys.argv[2]))
    else:
        run()
