"""Categorical emissions on a binary hidden-state tree with exact EM."""

import numpy as np

BLOCKS = (
    ("HomePlanet", "Destination", "Deck", "CabinNumber", "Side"),
    ("Age", "VIP", "BookingSize", "CryoSleep"),
    ("RoomService", "Spa", "VRDeck"),
    ("FoodCourt", "ShoppingMall"),
)
CHILDREN = ((0, 1), (2, 3), (4, 5))
SMOOTH = .25


def encode(raw, training):
    blocks = []
    cards = []
    for block in BLOCKS:
        columns, sizes = [], []
        for field in block:
            series = raw[field]
            if field in ("Age", "CabinNumber") or block in BLOCKS[2:]:
                positive_only = block in BLOCKS[2:]
                values = series.to_numpy(float)
                valid = np.isfinite(values)
                if positive_only:
                    valid &= values > 0
                sample = values[training][valid[training]]
                edges = np.unique(np.quantile(sample, np.arange(1, 12) / 12))
                code = np.zeros(len(series), dtype=int)
                if positive_only:
                    code[values == 0] = 1
                offset = 1 + int(positive_only)
                code[valid] = offset + np.searchsorted(edges, values[valid], side="right")
                size = offset + len(edges) + 1
            else:
                text = series.astype("string")
                vocab = {s: j + 1 for j, s in enumerate(sorted(text.iloc[training].dropna().unique()))}
                code = text.map(vocab).fillna(0).to_numpy(dtype=int)
                size = len(vocab) + 1
            columns.append(code)
            sizes.append(size)
        blocks.append(np.column_stack(columns))
        cards.append(sizes)
    return blocks, cards


def normalized(table):
    return table / table.sum(axis=-1, keepdims=True)


class Circuit:
    def __init__(self, cards, seed, states=4):
        rng = np.random.default_rng(seed)
        self.prior = np.full(states, 1 / states)
        self.edge = [normalized(rng.gamma(1, 1, (states, states)) + .1) for _ in range(6)]
        self.emission = [[normalized(rng.gamma(1, 1, (states, size)) + .1) for size in block] for block in cards]

    def forward(self, blocks):
        up = []
        for block, tables in zip(blocks, self.emission, strict=True):
            prob = np.ones((len(block), len(self.prior)))
            for codes, table in zip(block.T, tables, strict=True):
                prob *= table[:, codes].T
            up.append(prob)
        msg = []
        for a, b in CHILDREN:
            msg.extend((up[a] @ self.edge[a].T, up[b] @ self.edge[b].T))
            up.append(msg[a] * msg[b])
        return up, msg

    def density(self, blocks):
        up, msg = self.forward(blocks)
        return np.stack((up[6] @ self.prior, (msg[4] @ self.prior) * (msg[5] @ self.prior)))

    def expectation(self, blocks):
        up, msg = self.forward(blocks)
        mass = up[6] @ self.prior
        posterior = [None] * 7
        posterior[6] = up[6] * self.prior / mass[:, None]
        edges = [None] * 6
        for root in (6, 5, 4):
            for child in CHILDREN[root - 4]:
                down = posterior[root] / msg[child]
                edges[child] = self.edge[child] * (down.T @ up[child])
                posterior[child] = (down @ self.edge[child]) * up[child]
        return mass, posterior, edges

    def fit(self, blocks, steps=32):
        history = []
        for _ in range(steps):
            mass, states, edges = self.expectation(blocks)
            params = [self.prior, *self.edge, *(v for row in self.emission for v in row)]
            history.append(float(np.log(mass).sum() + SMOOTH * sum(np.log(v).sum() for v in params)))
            self.prior = normalized(states[6].sum(0) + SMOOTH)
            self.edge = [normalized(edge + SMOOTH) for edge in edges]
            for j, block in enumerate(blocks):
                for i, (codes, table) in enumerate(zip(block.T, self.emission[j], strict=True)):
                    count = np.stack([np.bincount(codes, weights=w, minlength=table.shape[1]) for w in states[j].T])
                    self.emission[j][i] = normalized(count + SMOOTH)
        assert np.all(np.diff(history) >= -1e-6)
        return history
