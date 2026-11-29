"""Partition persistent errors into incorrect booking totals and incorrect passenger assignments."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from honest_sequential_receipt_density_n28 import OUT,inputs,tied_six,FEES
from repeated_archive_misses_n26 import ART,ROOT,cohort
from verify_zero_receipt_density_n29 import apply,source,NAME


def run():
    frame,y,g,f,ids,_,_,seven,old=inputs();n=len(y)
    six=tied_six(old,seven,ids,y,f)
    b=six['random'][:,0]
    from scipy.special import logit
    margin=np.where(b,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy();known=cohort(frame.iloc[:n],y,f)[2]
    _,official,_=source(NAME,frame.iloc[n:])
    report={}
    for tag,v in six.items():
        common=(v==b[:,None]).all(1)
        views=[]
        for folder in [OUT,ART/'nov28_paired_view_interactions',ART/'nov29_marginal_service_patterns',ART/'nov29_zero_inflated_services']:
            with np.load(folder/'aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
                views.append(z[tag+'_scores' if folder==OUT else tag])
        density,model,mask,mix=views
        base=v[:,-1]^apply(density,margin,b,zero,common)
        np.testing.assert_array_equal(base[n:],official)
        shared=known&common[:n]&(base[:n]==b[:n])&((seven[:n]>=.5)==b[:n,None]).all(1)
        soft=np.c_[density[:,3:].mean(1),model[:,1].mean(1),mask[:,1:3].mean(1),mix[:,1]]
        undisputed=((soft[:n]>=0)==base[:n,None]).all(1)
        groups,inv,size=np.unique(g,return_inverse=True,return_counts=True)
        complete=np.bincount(inv,weights=known)==size
        positive=np.bincount(inv,weights=y)
        predicted=np.bincount(inv,weights=base[:n])
        diff=(predicted-positive)[inv]
        wrong=base[:n]!=y
        row={}
        for label,select in [('all_shared',shared),('unreached',shared&undisputed)]:
            m=select&wrong
            cases={'incomplete_order':~complete[inv],'solo':complete[inv]&(size[inv]==1),
                   'multiplayer_correct_total':complete[inv]&(size[inv]>1)&(diff==0),
                   'multiplayer_overpredicted':complete[inv]&(size[inv]>1)&(diff>0),
                   'multiplayer_underpredicted':complete[inv]&(size[inv]>1)&(diff<0)}
            assert np.all(np.column_stack(list(cases.values())).sum(axis=1)==1)
            row[label]=dict(passengers=int(select.sum()),errors=int(m.sum()),profiles={k:dict(errors=int((m&mask).sum()),
                no_positive_spending=int((m&mask&zero[:n]).sum()),originally_correct=int((select&~wrong&mask).sum()))
                for k,mask in cases.items()})
        report[tag]=row
    (ROOT/'reports/nov23_matched_learning_curve/group_unreached_errors.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['random']['unreached'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
