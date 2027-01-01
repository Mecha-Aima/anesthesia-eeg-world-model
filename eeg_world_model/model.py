"""The forecaster: an encoder for observed state, a drug-history encoder, and a recurrent rollout."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import STATE_SIZE, Config

STATE_INPUT = 2 * STATE_SIZE       # 97 values and 97 missingness flags
NUMERIC_INPUT = 14                 # the 7 numeric values and their flags
ACTION_INPUT = 8                   # 4 controls and their flags
CONTEXT_INPUT = 10                 # 5 patient descriptors and their flags


class SequenceEncoder(nn.Module):
    """Summarise an ordered sequence into one bounded vector."""

    def __init__(self, inputs: int, latent: int, kind: str = "gru"):
        super().__init__()
        self.kind = kind
        self.project = nn.Linear(inputs, latent)
        if kind == "gru":
            self.core = nn.GRU(latent, latent, batch_first=True)
        else:
            layer = nn.TransformerEncoderLayer(latent, 4, 2 * latent, dropout=0., batch_first=True)
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences and return the last step."""
        z = self.project(x)
        if self.kind == "gru":
            z = self.core(z)[0]
        else:
            pos = torch.arange(z.shape[1], device=z.device)[:, None]
            freq = torch.exp(torch.arange(0, z.shape[-1], 2, device=z.device) * (-np.log(10000) / z.shape[-1]))
            encoding = torch.zeros_like(z[0])
            encoding[:, 0::2], encoding[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
            causal = torch.ones(z.shape[1], z.shape[1], device=z.device, dtype=torch.bool).triu(1)
            z = self.core(z + encoding, mask=causal)
        return torch.tanh(z[:, -1])


class StateEncoder(nn.Module):
    """Turn the observed state history and patient context into the latent state z."""

    def __init__(self, spec: dict, cfg: Config):
        super().__init__()
        self.eeg = spec.get("eeg", True)
        inputs = STATE_INPUT if self.eeg else NUMERIC_INPUT
        self.sequence = SequenceEncoder(inputs, cfg.latent, spec.get("architecture", "gru"))
        self.fuse = nn.Linear(cfg.latent + CONTEXT_INPUT, cfg.latent)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Encode one state history; without EEG only the numeric channels and their flags are read."""
        if not self.eeg:
            x = torch.cat([x[..., :7], x[..., STATE_SIZE:STATE_SIZE + 7]], -1)
        return torch.tanh(self.fuse(torch.cat([self.sequence(x), context], -1)))


class ForecastModel(nn.Module):
    """Roll the latent state forward one 10-second block at a time under the recorded controls."""

    def __init__(self, spec: dict, cfg: Config):
        super().__init__()
        self.spec, self.cfg = spec, cfg
        d = cfg.latent
        self.encoder = StateEncoder(spec, cfg)
        self.transition = nn.GRUCell(d + ACTION_INPUT + CONTEXT_INPUT, d)
        self.drug = SequenceEncoder(ACTION_INPUT, d)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, STATE_SIZE))
        if spec["kind"] == "jepa":
            self.target = copy.deepcopy(self.encoder).requires_grad_(False)

    def rollout(self, x0: torch.Tensor, history: torch.Tensor, actions: torch.Tensor,
                context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Free-running forecast: only the first observed state is read, then the model feeds itself."""
        drugs = self.drug(history)
        z = self.encoder(x0, context)
        predictions, latents = [], []
        for j in range(actions.shape[1]):
            action = actions[:, j] if self.spec.get("future_actions", True) else torch.zeros_like(actions[:, j])
            z = self.transition(torch.cat([drugs, action, context], -1), z)
            predictions.append(self.head(z))
            latents.append(z)
        return torch.stack(predictions, 1), torch.stack(latents, 1)

    def forward(self, batch: dict[str, torch.Tensor], steps: int | None = None,
                teacher: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Forecast a batch; with `teacher` the encoder is refreshed with real observations each step."""
        steps = steps or self.cfg.steps
        if not teacher:
            return self.rollout(batch["x"][:, 0], batch["history"], batch["actions"][:, :steps],
                                batch["context"])
        drugs = self.drug(batch["history"])
        predictions, latents = [], []
        for j in range(steps):
            z = self.encoder(batch["x"][:, j], batch["context"])
            action = batch["actions"][:, j] if self.spec.get("future_actions", True) \
                else torch.zeros_like(batch["actions"][:, j])
            z = self.transition(torch.cat([drugs, action, batch["context"]], -1), z)
            predictions.append(self.head(z))
            latents.append(z)
        return torch.stack(predictions, 1), torch.stack(latents, 1)

    @torch.no_grad()
    def update_target(self) -> None:
        """Move the JEPA target encoder a little towards the online encoder."""
        if hasattr(self, "target"):
            for target, online in zip(self.target.parameters(), self.encoder.parameters()):
                target.lerp_(online, 1 - self.cfg.ema)


def build(name: str, spec: dict, cfg: Config) -> ForecastModel | None:
    """Create a model, or None for the two untrained baselines."""
    return None if spec["kind"] == "persistence" else ForecastModel(spec, cfg)
