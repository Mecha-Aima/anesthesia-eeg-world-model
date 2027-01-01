"""Losses and the training loop. Models are trained on real free-running forecasts from epoch one."""

import random

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .config import Config
from .dataset import loader, pk_expected
from .model import ForecastModel


def seed_all(seed: int) -> None:
    """Seed Python, NumPy and torch so a run repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average only over entries that were actually observed."""
    return (value * mask).sum() / mask.sum().clamp_min(1)


def observable_loss(pred: torch.Tensor, truth: torch.Tensor,
                    mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Huber error on the numeric channels and squared error on the spectrum."""
    numeric = masked_mean(F.smooth_l1_loss(pred[..., :7], truth[..., :7], reduction="none"), mask[..., :7])
    spectral = masked_mean((pred[..., 7:] - truth[..., 7:]) ** 2, mask[..., 7:])
    return numeric, spectral


def objective(model: ForecastModel, batch: dict, cfg: Config,
              scalers: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
    """Total loss for one batch, with every component kept separately."""
    pred, z = model(batch, cfg.steps)
    positions = [h - 1 for h in cfg.horizons]
    numeric, spectral = observable_loss(pred[:, positions], batch["y"][:, positions],
                                        batch["mask"][:, positions])
    zero = pred.sum() * 0
    latent, variance, pk, reconstruction = zero, zero, zero, zero

    if model.spec["kind"] == "jepa":
        with torch.no_grad():
            targets = torch.stack([model.target(batch["x"][:, h], batch["context"])
                                   for h in cfg.horizons], 1)
        latent = F.mse_loss(z[:, positions], targets)
        initial = model.encoder(batch["x"][:, 0], batch["context"])
        variance = F.relu(.1 - torch.sqrt(initial.var(0, unbiased=False) + 1e-4)).mean()
    if model.spec["kind"] == "autoencoder":
        decoded = model.head(model.encoder(batch["x"][:, 0], batch["context"]))
        n, s = observable_loss(decoded, batch["initial"], batch["x"][:, 0, -1, 97:])
        reconstruction = n + s
    if model.spec.get("pk", False):
        centre = torch.as_tensor(scalers["y"][0], device=device)
        scale = torch.as_tensor(scalers["y"][1], device=device)
        physical = pred * scale + centre
        before = torch.cat([(batch["initial"] * scale + centre)[:, None], physical[:, :-1]], 1)
        expected = pk_expected(before[:, :, [3, 5]], physical[:, :, [3, 5]],
                               before[:, :, [4, 6]], batch["k"][:, None])
        pk = (((physical[:, :, [4, 6]] - expected) / scale[[4, 6]]) ** 2).mean()

    total = (numeric + spectral + reconstruction + cfg.jepa_weight * latent
             + cfg.variance_weight * variance + cfg.pk_weight * pk)
    return total, dict(numeric=numeric, eeg=spectral, latent=latent,
                       variance=variance, pk=pk, reconstruction=reconstruction)


@torch.no_grad()
def validation_score(model: ForecastModel, rows: pd.DataFrame, cfg: Config,
                     scalers: dict, pk: dict, device: torch.device) -> float:
    """Checkpoint selection score: 60-second free-running BIS error, averaged per patient."""
    model.eval()
    errors = []
    for batch in loader(rows, cfg, scalers, pk):
        batch = {k: v.to(device) for k, v in batch.items()}
        pred, _ = model(batch, 6)
        errors.extend(((pred[:, -1, 0] - batch["y"][:, 5, 0]).abs()
                       * float(scalers["y"][1][0])).cpu().tolist())
    frame = rows[["subjectid"]].copy()
    frame["error"] = errors
    return float(frame.groupby("subjectid").error.mean().mean())


def train_model(model: ForecastModel, name: str, seed: int, index: pd.DataFrame, cfg: Config,
                scalers: dict, pk: dict, device: torch.device) -> ForecastModel:
    """Train for a fixed budget and keep the checkpoint with the best validation score."""
    folder = cfg.out / f"{name}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows = index[index.split == "train"], index[index.split == "val"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    best, history = float("inf"), []

    for epoch in range(cfg.epochs):
        model.train()
        totals, count = {}, 0
        for batch in loader(train_rows, cfg, scalers, pk, True, seed + epoch):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, parts = objective(model, batch, cfg, scalers, device)
            assert torch.isfinite(loss), f"Nonfinite loss: {name}, epoch {epoch + 1}"
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            model.update_target()
            n = len(batch["y"])
            count += n
            for key, value in dict(total=loss, **parts).items():
                totals[key] = totals.get(key, 0.) + float(value.detach()) * n
        score = validation_score(model, val_rows, cfg, scalers, pk, device)
        history.append(dict(epoch=epoch + 1, val_selection=score,
                            **{key: value / count for key, value in totals.items()}))
        pd.DataFrame(history).to_csv(folder / "train_history.csv", index=False)
        if score < best:
            best = score
            torch.save(dict(model=model.state_dict(), spec=model.spec, seed=seed,
                            epoch=epoch + 1, val_selection=score), folder / "train_best.pt")

    saved = torch.load(folder / "train_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    return model
