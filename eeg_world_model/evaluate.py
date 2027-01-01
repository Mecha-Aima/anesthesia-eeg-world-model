"""Per-patient metrics and the frozen family of paired comparisons."""

import numpy as np
import pandas as pd
import torch

from .config import Config
from .dataset import loader
from .model import ForecastModel

# (baseline, candidate, horizon seconds, metric, subset, required reduction).
# Every metric here is an error, so candidate minus baseline below zero is an improvement.
CONTRASTS = [
    ("persistence", "jepa", 60, "bis_mae", "all", 0.5),
    ("past30s_mean", "jepa", 60, "bis_mae", "all", 0.5),
    # Allocated in the analysis plan but not run in this screen; it still widens the intervals.
    ("action_transformer", "jepa", 60, "bis_mae", "all", 0.5),
    ("jepa_no_eeg", "jepa", 60, "bis_mae", "all", 0.2),
    ("jepa_no_eeg", "jepa", 300, "eeg_log_spectral_distance", "all", 0.1),
    ("numeric_gru", "eeg_supervised", 60, "bis_mae", "all", 0.2),
    ("numeric_gru", "eeg_supervised", 300, "eeg_log_spectral_distance", "all", 0.1),
    ("eeg_supervised", "jepa", 60, "bis_mae", "all", 0.2),
    ("autoencoder", "jepa", 60, "bis_mae", "all", 0.2),
    ("past30s_mean", "jepa", 60, "eeg_log_spectral_distance", "all", 0.1),
    ("past30s_mean", "jepa", 300, "eeg_log_spectral_distance", "all", 0.1),
    ("jepa_no_action", "jepa", 300, "bis_mae", "all", 0.2),
    ("jepa_no_action", "jepa", 300, "eeg_log_spectral_distance", "all", 0.1),
    ("jepa_no_action", "jepa", 300, "bis_mae", "large_change", 0.2),
    ("jepa_no_action", "jepa", 300, "eeg_log_spectral_distance", "large_change", 0.1),
    ("jepa", "jepa_pk", 300, "bis_mae", "all", 0.2),
    ("jepa", "jepa_pk", 300, "eeg_log_spectral_distance", "all", 0.1),
    ("jepa", "jepa_pk", 300, "propofol_ce_rmse", "all", 0.0),
    ("jepa", "jepa_pk", 300, "remifentanil_ce_rmse", "all", 0.0),
    ("persistence", "jepa", 300, "bis_mae", "all", 0.5),
    ("past30s_mean", "jepa", 300, "bis_mae", "all", 0.5),
    ("numeric_gru", "eeg_supervised", 300, "bis_mae", "all", 0.2),
    ("eeg_supervised", "jepa", 300, "bis_mae", "all", 0.2),
    ("autoencoder", "jepa", 300, "bis_mae", "all", 0.2),
    ("jepa_no_eeg", "jepa", 300, "bis_mae", "all", 0.2),
]


def baseline_prediction(batch: dict, name: str, cfg: Config, teacher: bool = False) -> torch.Tensor:
    """Repeat the last observed block, or the mean of the last three, for the whole forecast."""
    history = batch["x"][:, :cfg.steps] if teacher else batch["x"][:, :1]
    if name == "past30s_mean":
        values, mask = history[..., :97], history[..., 97:]
        pred = (values * mask).sum(2) / mask.sum(2).clamp_min(1)
    else:
        pred = history[:, :, -1, :97]
    return pred if teacher else pred.expand(-1, cfg.steps, -1)


@torch.no_grad()
def evaluate(model: ForecastModel | None, rows: pd.DataFrame, name: str, seed: int, cfg: Config,
             scalers: dict, pk: dict, cuts: dict, device: torch.device,
             split: str = "val") -> pd.DataFrame:
    """Score one model on every patient, at each horizon, for all windows and by dosing change.

    Free running is the forecast itself; teacher forcing refreshes the state with real
    observations each step and only diagnoses how much error builds up along the way.
    """
    centre, scale = scalers["y"]
    records = []
    if model is not None:
        model.eval()
    for subject, part in rows.groupby("subjectid", sort=True):
        for teacher in [False, True]:
            predictions, truths, masks = [], [], []
            for batch in loader(part, cfg, scalers, pk):
                batch = {k: v.to(device) for k, v in batch.items()}
                pred = (baseline_prediction(batch, name, cfg, teacher) if model is None
                        else model(batch, cfg.steps, teacher)[0])
                predictions.append(pred.cpu().numpy() * scale + centre)
                truths.append(batch["y"].cpu().numpy() * scale + centre)
                masks.append(batch["mask"].cpu().numpy().astype(bool))
            p, y, m = map(np.concatenate, [predictions, truths, masks])
            common = dict(model=name, seed=seed, split=split, subjectid=int(subject),
                          rollout="teacher" if teacher else "free")
            records += score(p, y, m, part, cfg, cuts, teacher, common)
    return pd.DataFrame(records)


def score(p: np.ndarray, y: np.ndarray, m: np.ndarray, part: pd.DataFrame, cfg: Config,
          cuts: dict, teacher: bool, common: dict) -> list[dict]:
    """Six metrics for one patient, at each horizon, for all windows and by dosing change."""
    records = []
    for h in cfg.horizons:
        j = h - 1
        large = part[f"change_{10 * h}"].to_numpy() > cuts[str(10 * h)]
        subsets = [("all", np.ones(len(part), bool))]
        if not teacher:
            subsets += [("large_change", large), ("smaller_change", ~large)]
        for subset, keep in subsets:
            if not keep.any():
                continue
            pp, yy, mm = p[keep, j], y[keep, j], m[keep, j]
            v, t = pp[:, 0], yy[:, 0]
            den = np.var(v) + np.var(t) + (v.mean() - t.mean()) ** 2
            good = mm[:, 7:]
            distance = np.sqrt(np.where(good, (pp[:, 7:] - yy[:, 7:]) ** 2, 0).sum(-1)
                               / good.sum(-1).clip(1))
            pc = pp[:, 7:] - pp[:, 7:].mean(-1, keepdims=True)
            yc = yy[:, 7:] - yy[:, 7:].mean(-1, keepdims=True)
            corr = (pc * yc).sum(-1) / np.maximum(np.sqrt((pc ** 2).sum(-1) * (yc ** 2).sum(-1)), 1e-12)
            values = dict(
                bis_mae=np.abs(v - t).mean(),
                bis_ccc=2 * np.mean((v - v.mean()) * (t - t.mean())) / den if den else 0.,
                propofol_ce_rmse=np.sqrt(np.mean((pp[:, 4] - yy[:, 4]) ** 2)),
                remifentanil_ce_rmse=np.sqrt(np.mean((pp[:, 6] - yy[:, 6]) ** 2)),
                eeg_log_spectral_distance=distance.mean(),
                eeg_spectral_correlation=corr.mean())
            row = dict(common, horizon=10 * h, subset=subset, windows=int(keep.sum()))
            records += [dict(row, metric=metric, value=float(value))
                        for metric, value in values.items()]
    return records


def aggregate(subject_metrics: pd.DataFrame) -> pd.DataFrame:
    """Average each metric over patients, giving every patient equal weight."""
    return subject_metrics.groupby(["model", "seed", "split", "rollout", "subset", "horizon", "metric"],
                                   as_index=False).value.mean()


def paired_effect(subject_metrics: pd.DataFrame, a: str, b: str, horizon: int,
                  metric: str, subset: str = "all") -> pd.DataFrame:
    """Per-patient error difference between two models, one column per training seed."""
    part = subject_metrics[(subject_metrics.rollout == "free") & (subject_metrics.horizon == horizon)
                           & (subject_metrics.metric == metric) & (subject_metrics.subset == subset)
                           & subject_metrics.model.isin([a, b])]
    table = part.pivot(index=["seed", "subjectid"], columns="model", values="value")
    if a not in table or b not in table or table.isna().any().any():
        raise ValueError("Missing model or patient; do not silently drop patients")
    return (table[b] - table[a]).unstack("seed")


def bootstrap_interval(values: np.ndarray, alpha: float, bootstrap: int,
                       seed: int = 1729) -> tuple[float, float]:
    """Percentile interval from resampling patients, not windows."""
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (bootstrap, len(values)), replace=True).mean(1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def paired_comparisons(subject_metrics: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Run the frozen comparison family with a Bonferroni-adjusted paired bootstrap."""
    level = cfg.alpha / len(CONTRASTS)
    rows = []
    for a, b, horizon, metric, subset, margin in CONTRASTS:
        row = dict(a=a, b=b, horizon=horizon, metric=metric, subset=subset, margin=margin,
                   interval_level=1 - level)
        try:
            delta = paired_effect(subject_metrics, a, b, horizon, metric, subset)
            values = delta.mean(axis=1).to_numpy()
            low, high = bootstrap_interval(values, level, cfg.bootstrap)
            per_seed = delta.mean(axis=0)
            row.update(subjects=len(delta), b_minus_a=float(values.mean()),
                       lower=float(low), upper=float(high),
                       beats_margin=bool(high < -margin and (per_seed < 0).all()),
                       **{f"delta_s{seed}": float(per_seed[seed]) for seed in per_seed.index})
        except (ValueError, KeyError) as exc:
            row.update(subjects=0, status=str(exc))
        rows.append(row)
    return pd.DataFrame(rows)
