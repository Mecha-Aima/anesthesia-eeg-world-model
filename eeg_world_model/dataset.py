"""Training-only scaling, the fitted pump equation, and the windowed PyTorch dataset."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import optimize
from torch.utils.data import DataLoader, Dataset

from .config import Config


def fit_scaler(values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return a median centre and a robust (IQR) scale, ignoring missing entries."""
    x = np.concatenate(values)
    centre = np.nanmedian(x, axis=0)
    low, high = np.nanpercentile(x, [25, 75], axis=0)
    scale = (high - low) / 1.349
    return (np.nan_to_num(centre).astype(np.float32),
            np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1).astype(np.float32))


def normalize(x: np.ndarray, scaler: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Scale a value and return it with a mask marking which entries were observed."""
    centre, scale = scaler
    mask = np.isfinite(x)
    return np.where(mask, (x - centre) / scale, 0).astype(np.float32), mask.astype(np.float32)


def pk_expected(cp0, cp1, ce0, k):
    """Effect-site concentration after 10 s, assuming plasma concentration moves linearly."""
    rate = k * 10 / 60
    decay = np.exp(-rate) if isinstance(rate, (float, np.ndarray)) else torch.exp(-rate)
    weight = (1 - decay) / rate
    return decay * ce0 + (weight - decay) * cp0 + (1 - weight) * cp1


def fit(cfg: Config) -> tuple[dict, dict]:
    """Fit scalers and one equilibration rate per drug on training cases only."""
    selected = pd.read_csv(cfg.out / "selected_cases.csv")
    samples = {"y": [], "a": [], "context": []}
    pk_pairs: dict[str, list] = {}
    with h5py.File(cfg.cases_file, "r") as data:
        for row in selected[selected.split == "train"].itertuples():
            caseid, family = int(row.caseid), row.family
            if str(caseid) not in data:
                continue
            group = data[str(caseid)]
            good = np.flatnonzero(group["valid"][:])
            if not len(good):
                continue
            take = good[np.linspace(0, len(good) - 1, min(len(good), cfg.scale_samples)).astype(int)]
            for key in ["y", "a"]:
                samples[key].append(group[key][:][take])
            samples["context"].append(group["context"][:][None])
            y, valid = group["y"][:], group["valid"][:]
            pair = np.flatnonzero(valid[:-1] & valid[1:])
            if not len(pair):
                continue
            pair = pair[np.linspace(0, len(pair) - 1, min(len(pair), 2000)).astype(int)]
            for name, cp, ce in [("P", 3, 4), (family, 5, 6)]:
                pk_pairs.setdefault(name, []).append(
                    np.stack([y[pair, cp], y[pair + 1, cp], y[pair, ce], y[pair + 1, ce]], -1))

    scalers = {key: fit_scaler(value) for key, value in samples.items()}
    np.savez(cfg.out / "scalers.npz",
             **{f"{key}_{kind}": v for key, pair in scalers.items()
                for kind, v in zip(["center", "scale"], pair)})

    pk = {}
    for family, parts in pk_pairs.items():
        pairs = np.concatenate(parts)
        pairs = pairs[np.isfinite(pairs).all(-1)]
        if not len(pairs):
            continue
        fitted = optimize.minimize_scalar(
            lambda k: float(np.mean((pk_expected(*pairs[:, :3].T, k) - pairs[:, 3]) ** 2)),
            bounds=(.01, 5.), method="bounded")
        scale = max(float(np.std(pairs[:, 3])), .1)
        pk[family] = dict(k=float(fitted.x), n=len(pairs),
                          normalized_rmse=float(np.sqrt(fitted.fun) / scale))
    (cfg.out / "pk_fit.json").write_text(json.dumps(pk, indent=2))
    assert all(v["n"] >= 100 and v["normalized_rmse"] <= .15 for v in pk.values()), \
        "The pump equation does not describe this data well; inspect pk_fit.json"
    return scalers, pk


def load_fit(cfg: Config) -> tuple[dict, dict]:
    """Read the scalers and pump fit written by `fit`."""
    saved = np.load(cfg.out / "scalers.npz")
    scalers = {k: (saved[f"{k}_center"], saved[f"{k}_scale"]) for k in ["y", "a", "context"]}
    return scalers, json.loads((cfg.out / "pk_fit.json").read_text())


class Windows(Dataset):
    """One forecast window: 30 s of observed state, 30 min of drug history, 5 min of controls."""

    def __init__(self, rows: pd.DataFrame, cfg: Config, scalers: dict, pk: dict):
        self.rows = rows.reset_index(drop=True)
        self.cfg, self.scalers, self.pk = cfg, scalers, pk

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        row = self.rows.iloc[item]
        cfg = self.cfg
        i, h, steps = int(row.anchor), cfg.history, cfg.steps
        with h5py.File(cfg.cases_file, "r") as data:
            group = data[str(row.caseid)]
            y, ym = normalize(group["y"][i - h + 1:i + steps + 1], self.scalers["y"])
            x = np.stack([np.concatenate([y[k:k + h], ym[k:k + h]], -1) for k in range(steps + 1)])
            history = np.full((cfg.drug_history, 4), np.nan, np.float32)
            past = group["a"][max(0, i - cfg.drug_history + 1):i + 1]
            history[-len(past):] = past
            a, am = normalize(group["a"][i + 1:i + steps + 1], self.scalers["a"])
            ah, ahm = normalize(history, self.scalers["a"])
            c, cm = normalize(group["context"][:], self.scalers["context"])
        value = dict(x=x, y=y[h:], mask=ym[h:], initial=y[h - 1],
                     actions=np.concatenate([a, am], -1), history=np.concatenate([ah, ahm], -1),
                     context=np.concatenate([c, cm]),
                     k=np.array([self.pk["P"]["k"], self.pk[row.family]["k"]], np.float32))
        return {key: torch.from_numpy(v.copy()) for key, v in value.items()}


def loader(rows: pd.DataFrame, cfg: Config, scalers: dict, pk: dict,
           shuffle: bool = False, seed: int = 2027) -> DataLoader:
    """Batch windows in a fixed order unless shuffling is asked for."""
    return DataLoader(Windows(rows, cfg, scalers, pk), batch_size=cfg.batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


def action_change_scores(rows: pd.DataFrame, cfg: Config, scalers: dict) -> pd.DataFrame:
    """Largest future control deviation from the anchor block, in training scale units."""
    result = pd.DataFrame(index=rows.index)
    with h5py.File(cfg.cases_file, "r") as data:
        for caseid, part in rows.groupby("caseid"):
            actions = data[str(caseid)]["a"][:]
            for h in cfg.horizons:
                result.loc[part.index, f"change_{10 * h}"] = [
                    float(np.max(np.abs((actions[i + 1:i + h + 1] - actions[i]) / scalers["a"][1])))
                    for i in part.anchor]
    assert np.isfinite(result.to_numpy()).all()
    return result


def action_thresholds(index: pd.DataFrame, cfg: Config, scalers: dict) -> tuple[pd.DataFrame, dict]:
    """Label every window by how much dosing changes ahead of it, cutting at a training quantile."""
    changes = action_change_scores(index, cfg, scalers)
    index = index.join(changes)
    train = changes.loc[index[index.split == "train"].index]
    cuts = {str(10 * h): float(train[f"change_{10 * h}"].quantile(cfg.action_quantile))
            for h in cfg.horizons}
    Path(cfg.out / "action_thresholds.json").write_text(json.dumps(cuts, indent=2))
    index.to_csv(cfg.out / "windows.csv", index=False)
    return index, cuts
