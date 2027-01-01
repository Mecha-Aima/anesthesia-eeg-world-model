"""Rebuild results.md and the effects figure from the CSVs in this folder."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
ORDER = ["persistence", "past30s_mean", "numeric_gru", "eeg_supervised", "autoencoder",
         "jepa_no_eeg", "jepa_no_action", "jepa", "jepa_pk"]
LABELS = {"persistence": "Nothing changes (last value)", "past30s_mean": "Average of the last 30 s",
          "numeric_gru": "Supervised, no EEG spectra", "eeg_supervised": "Supervised, with EEG",
          "autoencoder": "Autoencoder", "jepa_no_eeg": "JEPA, no EEG spectra",
          "jepa_no_action": "JEPA, no planned doses", "jepa": "JEPA", "jepa_pk": "JEPA + pump equation"}
HORIZONS = [10, 30, 60, 300]


def table(summary: pd.DataFrame, metric: str, digits: int = 3) -> str:
    """One markdown table: models down the side, forecast horizons across the top."""
    part = summary[summary.metric == metric].set_index(["model", "horizon"])["mean"]
    lines = ["| Model | " + " | ".join(f"{h} s" for h in HORIZONS) + " |",
             "|---|" + "---|" * len(HORIZONS)]
    for model in ORDER:
        cells = [f"{part[(model, h)]:.{digits}f}" for h in HORIZONS]
        lines.append(f"| {LABELS[model]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def effects_figure(comparisons: pd.DataFrame, path: Path) -> None:
    """Five-minute BIS comparisons with their adjusted intervals, zero marked."""
    part = comparisons[(comparisons.horizon == 300) & (comparisons.metric == "bis_mae")
                       & (comparisons.subset == "all") & comparisons.subjects.gt(0)]
    part = part.iloc[::-1]
    names = [f"{LABELS.get(b, b)}\nminus {LABELS.get(a, a)}" for a, b in zip(part.a, part.b)]
    y = range(len(part))
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(part) + 1.2))
    ax.errorbar(part.b_minus_a, y, xerr=[part.b_minus_a - part.lower, part.upper - part.b_minus_a],
                fmt="o", color="#225577", ecolor="#88aacc", capsize=3)
    ax.axvline(0, color="#999999", lw=1)
    ax.set(yticks=list(y), xlabel="Change in 5-minute BIS error (points); left of zero is better",
           title="Five-minute forecasts, 49 validation patients")
    ax.set_yticklabels(names, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main() -> None:
    """Write results.md and figures/paired_effects_300s.png."""
    summary = pd.read_csv(HERE / "seed_summary.csv")
    summary = summary[(summary.split == "val") & (summary.rollout == "free") & (summary.subset == "all")]
    comparisons = pd.read_csv(HERE / "paired_comparisons.csv")
    comparisons = comparisons[comparisons.split == "val"]
    effects_figure(comparisons, HERE / "figures" / "paired_effects_300s.png")
    text = f"""# Results

Mean over the two training seeds, averaged per patient, on the 49 validation patients.
Free-running forecasts: the model sees the state history once and then feeds itself.
The held-out test patients have never been scored.

## BIS error (points, lower is better)

{table(summary, "bis_mae")}

## EEG spectral distance (dB, lower is better)

{table(summary, "eeg_log_spectral_distance")}

## Agreement with the observed BIS (CCC, higher is better)

{table(summary, "bis_ccc")}

Per-seed values are in `seed_summary.csv`, every patient-level score in `metrics.csv`,
and the comparison family with its intervals in `paired_comparisons.csv`.
"""
    (HERE / "results.md").write_text(text)


if __name__ == "__main__":
    main()
