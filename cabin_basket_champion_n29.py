"""Reproduce the scored cabin and spending release before evaluating any additional corrections."""
import json

import numpy as np

from coupled_service_champion_n29 import ART, ROOT, data as previous_data, source
from verify_cabin_basket_concordance_n29 import NAME, edit


def data():
    f,y,g,ids,folds,conf,previous,masks,solo=previous_data()
    n=len(y)
    receipt=json.loads((ROOT/'reports'/NAME/'followup_result.json').read_text())
    assert receipt['ref']=='59109605' and receipt['score']==.82534
    _,official,digest=source(NAME,f.iloc[n:])
    assert digest=='e463fee1328f805bdf3da915fd5eba68807d0a721cbd5658095357b20e5ced05'
    current={}
    with np.load(ART/'nov29_cabin_basket_dependence/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag,b in previous.items():
            flip=edit(z[tag],b,conf)
            current[tag]=b^flip
            np.testing.assert_array_equal(current[tag][n:],official)
            for name in ('shared','hard','persistent_solo'):
                masks[tag][name]=masks[tag][name]&~flip[:n]
    return f,y,g,ids,folds,conf,current,masks,solo
