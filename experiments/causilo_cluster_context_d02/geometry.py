"""Compute regional training supports and query positions from the unlabelled manifest."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 441
K = 6
CATEGORICAL = ["HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"]
SPENDING = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall", "TotalPaid"]


def manifest_coordinates(x, train):
    num = x.drop(columns=CATEGORICAL).copy()
    num[SPENDING] = np.log1p(num[SPENDING])
    impute = SimpleImputer(strategy="median").fit(num.iloc[train])
    missing = num.isna().to_numpy(dtype=float)
    filled = impute.transform(num)
    scaler = StandardScaler().fit(filled[train])
    cat = x[CATEGORICAL].astype("string").fillna("?").to_numpy(str)
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(cat[train])
    return np.c_[scaler.transform(filled), missing, enc.transform(cat)]


def distances(x, train, query, *, query_radius=False):
    fields = manifest_coordinates(x, train)
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED, algorithm="lloyd").fit(fields[train])
    training_distance = km.transform(fields[train])
    assignment = km.predict(fields[query])
    if query_radius:
        radius = km.transform(fields[query])[np.arange(len(query)), assignment]
        return training_distance, assignment, radius
    return training_distance, assignment
