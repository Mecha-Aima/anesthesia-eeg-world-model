"""Settings and constants shared by every stage of the pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

NUMERIC = ["BIS", "SR", "SEF", "P_CP", "P_CE", "R_CP", "R_CE"]
BOUNDS = [(0, 100), (0, 100), (0, 64), (0, 30), (0, 30), (0, 100), (0, 100)]
GASES = ["INSP_SEVO", "EXP_SEVO", "INSP_DES", "EXP_DES", "FIN2O", "FEN2O", "MAC", "PAMB_MBAR"]
SPECTRAL_BINS = 90
STATE_SIZE = len(NUMERIC) + SPECTRAL_BINS  # 97 values per 10-second block

MODELS = {
    "persistence": dict(kind="persistence"),
    "past30s_mean": dict(kind="persistence"),
    "numeric_gru": dict(kind="supervised", eeg=False),
    "eeg_supervised": dict(kind="supervised"),
    "autoencoder": dict(kind="autoencoder"),
    "jepa_no_eeg": dict(kind="jepa", eeg=False),
    "jepa_no_action": dict(kind="jepa", future_actions=False),
    "jepa": dict(kind="jepa"),
    "jepa_pk": dict(kind="jepa", pk=True),
}


@dataclass
class Config:
    """Everything the medium-scale screening run was configured with."""

    out: Path = Path("runs/medium")
    seed: int = 2027
    seeds: tuple[int, ...] = (2027, 2028)
    split_seed: int = 1729
    history: int = 3          # 3 x 10 s of observed state
    drug_history: int = 180   # 180 x 10 s = 30 min of past drug blocks
    steps: int = 30           # 30 x 10 s = 5 min forecast
    horizons: tuple[int, ...] = (1, 3, 6, 30)  # scored at 10, 30, 60 and 300 s
    latent: int = 64
    lr: float = 3e-4
    batch: int = 32
    epochs: int = 20
    sqi: int = 80             # minimum BIS signal quality index
    washout: int = 300        # seconds excluded around any volatile exposure
    min_seconds: int = 900    # minimum usable recording per case
    jepa_weight: float = 1.0
    variance_weight: float = 0.1
    pk_weight: float = 0.1
    ema: float = 0.99
    case_limit: int | None = 480
    window_cap: int | None = 64
    scale_samples: int = 256
    bootstrap: int = 20000
    alpha: float = 0.05
    action_quantile: float = 0.75
    models: tuple[str, ...] = tuple(MODELS)
    excluded_cases: tuple[int, ...] = (325, 2733)
    splits: dict[str, float] = field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})

    @property
    def cases_file(self) -> Path:
        """Path of the processed HDF5 written by the prepare stage."""
        return self.out / "cases.h5"
