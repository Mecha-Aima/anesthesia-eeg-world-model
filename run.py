"""One entry point for the whole experiment: prepare, train, evaluate, export.

    python run.py prepare            # download VitalDB and build the windows
    python run.py train              # fit every model, both seeds
    python run.py evaluate           # per-patient metrics and paired comparisons
    python run.py export jepa        # TorchScript or ONNX
"""

import argparse
from pathlib import Path

import pandas as pd

from eeg_world_model import dataset, evaluate as evaluation, train as training
from eeg_world_model.config import MODELS, Config
from eeg_world_model.data import prepare
from eeg_world_model.model import build


def load_index(cfg: Config) -> pd.DataFrame:
    """Read the window index written by the prepare stage."""
    return pd.read_csv(cfg.out / "windows.csv")


def command_prepare(cfg: Config, args: argparse.Namespace) -> None:
    """Download the cohort, build 10-second blocks and write the window index."""
    index = prepare(cfg, cache=Path(args.cache) if args.cache else None)
    scalers, _ = dataset.fit(cfg)
    dataset.action_thresholds(index, cfg, scalers)


def command_train(cfg: Config, args: argparse.Namespace) -> None:
    """Fit every learned model for every seed, keeping the best validation checkpoint."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index, (scalers, pk) = load_index(cfg), dataset.load_fit(cfg)
    for seed in cfg.seeds:
        for name in args.models or cfg.models:
            spec = MODELS[name]
            if spec["kind"] == "persistence":
                continue
            training.seed_all(seed)
            model = build(name, spec, cfg).to(device)
            training.train_model(model, name, seed, index, cfg, scalers, pk, device)


def command_evaluate(cfg: Config, args: argparse.Namespace) -> None:
    """Score every model on the validation patients and run the frozen comparisons."""
    import json

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index, (scalers, pk) = load_index(cfg), dataset.load_fit(cfg)
    cuts = json.loads((cfg.out / "action_thresholds.json").read_text())
    rows = index[index.split == args.split]
    parts = []
    for seed in cfg.seeds:
        for name in cfg.models:
            spec = MODELS[name]
            model = build(name, spec, cfg)
            if model is not None:
                saved = torch.load(cfg.out / f"{name}_s{seed}" / "train_best.pt",
                                   map_location=device, weights_only=False)
                model.load_state_dict(saved["model"])
                model = model.to(device)
            parts.append(evaluation.evaluate(model, rows, name, seed, cfg, scalers, pk, cuts, device, args.split))
    subject_metrics = pd.concat(parts, ignore_index=True)
    subject_metrics.to_csv(cfg.out / "subject_metrics.csv", index=False)
    evaluation.aggregate(subject_metrics).to_csv(cfg.out / "metrics.csv", index=False)
    evaluation.paired_comparisons(subject_metrics, cfg).to_csv(cfg.out / "paired_comparisons.csv", index=False)


def command_export(cfg: Config, args: argparse.Namespace) -> None:
    """Write one trained model out as TorchScript or ONNX."""
    import torch
    from eeg_world_model.export import export
    model = build(args.model, MODELS[args.model], cfg)
    saved = torch.load(cfg.out / f"{args.model}_s{args.seed}" / "train_best.pt",
                       map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    suffix = "onnx" if args.format == "onnx" else "pt"
    print(export(model, cfg, cfg.out / f"{args.model}_s{args.seed}.{suffix}", args.format))


def main() -> None:
    """Parse the command line and run one stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/medium", help="where runs are written")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_parser = sub.add_parser("prepare", help="download VitalDB and build windows")
    prepare_parser.add_argument("--cache", help="folder holding .vital files already downloaded")
    prepare_parser.set_defaults(run=command_prepare)

    train_parser = sub.add_parser("train", help="fit the models")
    train_parser.add_argument("--models", nargs="*", help="a subset of the nine conditions")
    train_parser.set_defaults(run=command_train)

    evaluate_parser = sub.add_parser("evaluate", help="metrics and paired comparisons")
    evaluate_parser.add_argument("--split", default="val", choices=["val", "test"])
    evaluate_parser.set_defaults(run=command_evaluate)

    export_parser = sub.add_parser("export", help="TorchScript or ONNX")
    export_parser.add_argument("model", choices=[n for n, s in MODELS.items() if s["kind"] != "persistence"])
    export_parser.add_argument("--seed", type=int, default=2027)
    export_parser.add_argument("--format", default="torchscript", choices=["torchscript", "onnx"])
    export_parser.set_defaults(run=command_export)

    args = parser.parse_args()
    args.run(Config(out=Path(args.out)), args)


if __name__ == "__main__":
    main()
