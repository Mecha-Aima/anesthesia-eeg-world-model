"""Export a trained forecaster to TorchScript or ONNX for use outside this repository."""

from pathlib import Path

import torch
from torch import nn

from .config import Config
from .model import ACTION_INPUT, CONTEXT_INPUT, NUMERIC_INPUT, STATE_INPUT, ForecastModel


class Rollout(nn.Module):
    """Tensors in, five minutes of forecast out: the free-running path with no Python dictionaries."""

    def __init__(self, model: ForecastModel):
        super().__init__()
        self.model = model

    def forward(self, state: torch.Tensor, history: torch.Tensor, actions: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        """Forecast every future block from one observed state history."""
        return self.model.rollout(state, history, actions, context)[0]


def example_inputs(model: ForecastModel, cfg: Config) -> tuple[torch.Tensor, ...]:
    """One batch of correctly shaped zeros, for tracing and for ONNX."""
    inputs = STATE_INPUT if model.spec.get("eeg", True) else NUMERIC_INPUT
    return (torch.zeros(1, cfg.history, inputs),
            torch.zeros(1, cfg.drug_history, ACTION_INPUT),
            torch.zeros(1, cfg.steps, ACTION_INPUT),
            torch.zeros(1, CONTEXT_INPUT))


def export(model: ForecastModel, cfg: Config, path: Path, fmt: str = "torchscript") -> Path:
    """Write the forecaster to `path` as TorchScript or ONNX."""
    model.eval()
    wrapper = Rollout(model)
    inputs = example_inputs(model, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "onnx":
        torch.onnx.export(wrapper, inputs, str(path),
                          input_names=["state", "drug_history", "future_actions", "context"],
                          output_names=["forecast"],
                          dynamic_axes={name: {0: "batch"} for name in
                                        ["state", "drug_history", "future_actions", "context", "forecast"]})
    else:
        torch.jit.save(torch.jit.trace(wrapper, inputs), str(path))
    return path
