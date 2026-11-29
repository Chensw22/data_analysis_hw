"""Replay both 82.534% files and align new evidence to the passengers they classify alike."""
import json

import numpy as np

from cabin_basket_champion_n29 import ART,ROOT,data as champion,source
from verify_missing_age_distribution_n29 import NAME,edit


def data():
    f,y,g,ids,folds,conf,first,masks,solo=champion()
    n=len(y)
    path=ROOT/'reports'/NAME/'online_attempts/20261129T152745953899Z.json'
    rec=json.loads(path.read_text())
    assert rec['submission_ref']=='59110280' and rec['evaluation']['Status']=='COMPLETE'
    assert float(rec['evaluation']['Public Score'])==.82534
    _,official,digest=source(NAME,f.iloc[n:])
    assert digest==rec['file_sha256']
    agreed={}
    with np.load(ART/'nov29_marginalize_missing_registration/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag,b in first.items():
            diff=edit(z[tag],z['missing'],b)
            np.testing.assert_array_equal((b^diff)[n:],official)
            assert diff[n:].sum()==8
            agreed[tag]=~diff
    return f,y,g,ids,folds,conf,first,masks,solo,agreed
