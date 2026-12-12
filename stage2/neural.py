"""LSTM encoder-decoder using the last point of each causal window for scoring."""

from time import perf_counter

import numpy as np
import torch
import pandas as pd
from torch import nn

from .data import (
    FIT,
    STOP,
    NORMAL,
    OUT,
    SEEDS,
    SIGNALS,
    segments,
    ends,
    load,
    save,
    training_source,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 512


class LSTMAE(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.encoder = nn.LSTM(dim, width, batch_first=True)
        self.latent = nn.Linear(width, 32)
        self.decoder = nn.LSTM(32, width, batch_first=True)
        self.output = nn.Linear(width, dim)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.latent(h[-1]).unsqueeze(1).expand(-1, x.size(1), -1)
        return self.output(self.decoder(z)[0])


def windows(x, t, window, step=1):
    indices = ends(t, window, step)
    # Unfold returns a view. Materialize only one batch on GPU at a time.
    mat = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    view = mat.unfold(0, window, 1).transpose(1, 2)
    return view, indices


@torch.no_grad()
def errors(model, data, window, full=False):
    model.eval()
    view, idx = data
    parts = []
    for rows in torch.as_tensor(idx - window + 1, device=DEVICE).split(BATCH):
        batch = view[rows]
        err = (model(batch) - batch).square()
        parts.append(err.mean((1, 2)) if full else err[:, -1])
    return torch.cat(parts).cpu().numpy()


def scores(err, scale):
    return dict(
        mean=err.mean(axis=1),
        top5=np.partition(err, -5)[:, -5:].mean(axis=1),
        norm=np.partition(err / scale, -5)[:, -5:].mean(axis=1),
    )


def normalize(x, prep):
    return ((x[:, prep["cols"]] - prep["center"]) / prep["std"]).astype("f")


def detrend(x, t):
    """Remove the recent local level of analyzer readings within continuous segments."""
    z = x.copy()
    for left, right in segments(t):
        for j, name in enumerate(SIGNALS):
            if name.startswith("AIT"):
                series = pd.Series(x[left:right, j])
                z[left:right, j] -= series.rolling(300, min_periods=1).mean().to_numpy()
    return z


def fit(x, t, v, vt, window, width, sensors, mixed, seed, dest, local=False):
    key = (
        f"AE{window}_h{width}"
        + ("_sensor" if sensors else "")
        + ("_mixed" if mixed else "")
        + f"_{seed}"
    )
    if local:
        key = key.replace("AE60_", "AE60_local_")
        x = np.vstack(
            [
                detrend(x[a:b], t[a:b])
                for a, b in [(0, FIT), (FIT, STOP), (STOP, NORMAL)]
            ]
        )
        v = detrend(v, vt)
    torch.manual_seed(seed)
    cols = [
        i
        for i, tag in enumerate(SIGNALS)
        if not sensors or not (tag.startswith(("MV", "UV")) or tag[1:].isdigit())
    ]
    cutoff = len(x) - 90000 if mixed else FIT
    raw = x[:cutoff, cols]
    prep = dict(cols=cols, center=raw.mean(axis=0), std=raw.std(axis=0))
    prep["std"][prep["std"] < 1e-7] = 1.0
    z = normalize(x, prep)
    training, idx = windows(z[:cutoff], t[:cutoff], window, 12)
    tune = windows(z[cutoff : cutoff + 45000], t[cutoff : cutoff + 45000], window, 12)
    cal = windows(
        z[cutoff + 45000 : cutoff + 90000], t[cutoff + 45000 : cutoff + 90000], window
    )
    model = LSTMAE(len(cols), width).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    history, best, epoch_best = [], np.inf, 0
    start = perf_counter()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, 21):
        model.train()
        total = torch.zeros((), device=DEVICE)
        order = torch.as_tensor(idx - window + 1, device=DEVICE)[
            torch.randperm(len(idx), device=DEVICE)
        ]
        for rows in order.split(BATCH):
            batch = training[rows]
            opt.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(rows)
        check = float(errors(model, tune, window, full=True).mean())
        history.append([float(total) / len(idx), check])
        print(key, epoch, history[-1], flush=True)
        if check < best:
            best, epoch_best = check, epoch
            torch.save(model.state_dict(), dest / f"{key}.pt")
        if epoch - epoch_best >= 4:
            break
    seconds = perf_counter() - start
    model.load_state_dict(
        torch.load(dest / f"{key}.pt", map_location=DEVICE, weights_only=True)
    )
    scale = np.maximum(errors(model, tune, window).mean(axis=0), 0.01)
    np.savez(dest / f"{key}_prep.npz", **prep, scale=scale)
    val = windows(normalize(v, prep), vt, window)
    ref = scores(errors(model, cal, window), scale)
    values = scores(errors(model, val, window), scale)
    np.savez_compressed(
        dest / f"{key}.npz",
        rows=val[1],
        **values,
        **{"ref_" + k: a for k, a in ref.items()},
    )
    return key, dict(
        window=window,
        width=width,
        sensors=sensors,
        mixed=mixed,
        local=local,
        seed=seed,
        train_seconds=seconds,
        loss=history,
        best_epoch=epoch_best,
        windows=len(idx),
        parameters=sum(p.numel() for p in model.parameters()),
        device=str(DEVICE),
        peak_MB=torch.cuda.max_memory_allocated() / 1e6
        if DEVICE.type == "cuda"
        else None,
    )


def train():
    dest = OUT / "neural"
    dest.mkdir(parents=True)
    training_source(dest)
    x, _, t = load("train")
    v, _, vt = load("validation")
    jobs = [(60, 64, False, False, s) for s in SEEDS]
    jobs += [
        (w, h, s, m, 42)
        for w, h, s, m in [
            (30, 64, False, False),
            (120, 64, False, False),
            (60, 32, False, False),
            (60, 128, False, False),
            (60, 64, True, False),
            (60, 64, False, True),
        ]
    ]
    records = {}
    for job in jobs:
        key, rec = fit(x, t, v, vt, *job, dest)
        records[key] = rec
        save(dest / "progress.json", records)
    for seed in SEEDS:
        key, rec = fit(x, t, v, vt, 60, 64, False, False, seed, dest, local=True)
        records[key] = rec
        save(dest / "progress.json", records)
    save(dest / "models.json", records)


if __name__ == "__main__":
    train()
