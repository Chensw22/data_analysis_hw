"""Replay the scored 82.464% release as the reference for subsequent paired experiments."""
import json

import numpy as np

from age_hazard_evidence_n29 import ART, ROOT, data as parent_data
from coupled_service_families_n29 import policies
from verify_coupled_service_families_n29 import NAME, RULE, source


def data():
    frame,y,g,ids,folds,conf,previous,masks,solo=parent_data()
    n=len(y)
    score=json.loads((ROOT/'reports'/NAME/'followup_result.json').read_text())
    assert score['ref']=='59105828' and score['score']==.82464
    _,official,_=source(NAME,frame.iloc[n:])
    current={}
    with np.load(ART/'nov29_coupled_service_families/aligned.npz') as packet:
        for field,value in [('ids',ids),('y',y)]:
            np.testing.assert_array_equal(packet[field],value)
        for tag,old in previous.items():
            edit=policies(packet[tag],old,conf)[RULE]
            current[tag]=old^edit
            np.testing.assert_array_equal(current[tag][n:],official)
            # These three populations require every preceding release and the
            # new incumbent to agree. The other populations describe raw rows.
            for scope in ['shared','hard','persistent_solo']:
                masks[tag][scope]=masks[tag][scope]&~edit[:n]
    return frame,y,g,ids,folds,conf,current,masks,solo
