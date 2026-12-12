"""Episodic prototypes and open-set nearest-neighbour rejection."""

import numpy as np
import torch
from torch import nn
from sklearn.metrics.pairwise import euclidean_distances
from xgboost import XGBClassifier

from detection.metrics import budget_threshold


def episode(k, rng):
    if k == 1:
        # Within-event support and query are separate, nonoverlapping windows.
        return np.split(rng.permutation(3), [1])
    a, b = np.array_split(rng.permutation(k), 2)
    return [(3 * block[:, None] + np.arange(3)).ravel() for block in (a, b)]


def logits(z, centers):
    return -((z[:, None] - centers[None]) ** 2).sum(-1)


def protonet(normal, positive, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = torch.from_numpy(normal)
    p = torch.from_numpy(positive.reshape(-1, normal.shape[1]))
    model = nn.Sequential(nn.Linear(n.size(1), 64), nn.ReLU(), nn.Linear(64, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(150):
        s, q = episode(len(positive), rng)
        a, b = np.split(rng.choice(len(n), 2 * len(q), replace=False), 2)
        centers = torch.stack([model(n[a]).mean(0), model(p[s]).mean(0)])
        z = model(torch.cat([n[b], p[q]]))
        target = torch.arange(2).repeat_interleave(len(q))
        loss = nn.functional.cross_entropy(logits(z, centers), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model, torch.stack([model(n).mean(0), model(p).mean(0)])


def trees(normal, positive, seed):
    x = np.vstack([normal, positive.reshape(-1, normal.shape[1])])
    y = (np.arange(len(x)) >= len(normal)).astype(int)
    return XGBClassifier(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.07,
        min_child_weight=0.1,
        scale_pos_weight=len(normal) / y.sum(),
        n_jobs=2,
        random_state=seed,
        tree_method="hist",
    ).fit(x, y)


def score(method, model, x):
    if method == "XGB":
        return model.predict_proba(x)[:, 1].astype(float)
    with torch.no_grad():
        net, c = model
        # Log odds avoid saturation when calibrating the upper tail.
        z = logits(net(torch.from_numpy(x)), c)
        return (z[:, 1] - z[:, 0]).numpy().astype(float)


def nearest(x, ref):
    """Bound the distance matrix size and take one square root per query."""
    ref = np.asarray(ref, dtype=float)
    result = np.empty(len(x))
    batch = 2048
    for i in range(0, len(x), batch):
        block = np.asarray(x[i : i + batch], dtype=float)
        distances = euclidean_distances(block, ref, squared=True)
        result[i : i + batch] = distances.min(axis=1)
        del distances
    return np.sqrt(result)


def radii(known):
    # Each reference event is held out in turn, including all its windows.
    d = np.concatenate(
        [
            nearest(event, np.delete(known, i, axis=0).reshape(-1, known.shape[2]))
            for i, event in enumerate(known)
        ]
    )
    return budget_threshold(d, 0.05), d


def decide(d_normal, d_known, r_normal, r_known, reject, gate=False):
    n, k = d_normal / r_normal, d_known / r_known
    pred = (n >= 1).astype(int) if gate else (k < n).astype(int)
    if reject:
        pred[np.minimum(n, k) >= 1] = 2
    return pred
