"""Label-free booking and cabin position in the combined official manifest."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
NAMES=["BookingNumber","PassengerInBooking","LowerCabinBookingOffset","HigherCabinBookingOffset"]


def position_fields():
    manifest=pd.concat([pd.read_csv(ROOT/"data/official"/f"{s}.csv",usecols=["PassengerId","Cabin"]) for s in ("train","test")],ignore_index=True)
    ids=manifest.PassengerId.to_numpy(str)
    parts=manifest.PassengerId.str.split("_",expand=True).astype(int)
    order,slot=parts[0].to_numpy(),parts[1].to_numpy()
    pos=manifest.Cabin.str.extract(r"^([A-Z])/([0-9]+)/([PS])$")
    pos.columns=["Deck","Berth","Side"]
    pos["Berth"]=pd.to_numeric(pos["Berth"])
    pos["BookingNumber"]=order
    offsets=np.full((len(ids),2),np.nan)
    for _,deckside in pos.dropna().groupby(["Deck","Side"]):
        cabins={b:np.unique(g.BookingNumber) for b,g in deckside.groupby("Berth")}
        levels=np.array(sorted(cabins))
        for (at,own),rows in deckside.groupby(["Berth","BookingNumber"]).groups.items():
            rank=levels.searchsorted(at)
            for i,step in enumerate((-1,1)):
                j=rank+step
                while 0<=j<len(levels):
                    other=cabins[levels[j]]
                    other=other[other!=own]
                    if len(other):
                        offsets[rows,i]=np.median(other)-own
                        break
                    j+=step
    features=pd.DataFrame(np.column_stack([order,slot,offsets]),columns=NAMES)
    assert features.iloc[:, :2].notna().all().all()
    assert features.loc[pos.Berth.isna(),NAMES[2:]].isna().all().all()
    return ids,features
