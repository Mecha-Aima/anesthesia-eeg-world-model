# Anaesthesia EEG world model

Can a model watch a patient's brain signal during surgery, see the drug doses the
anaesthetist is about to give, and say where the depth of anaesthesia is heading over
the next five minutes?

This repository holds the experiment I built to answer that, on public surgical
recordings from [VitalDB](https://vitaldb.net/dataset): the data pipeline, the models,
the scoring, and the results as they came out. The short answer is that five-minute
forecasting works better than the obvious rules of thumb, and that the fancy part of
the model — the world-model training objective I was actually testing — did not earn
its place. Both halves are written up below.

![Forecast error against forecast length](results/figures/horizon_summary.png)

*Left: error in the depth-of-anaesthesia index. Right: error in the EEG spectrum.
Both grow with how far ahead the model is asked to look.*

---

## The question, in plain terms

During general anaesthesia a monitor reads the patient's EEG (the electrical activity
of the brain) from a forehead sensor and turns it into a single number, the **BIS**
index, between 0 and 100. Lower means deeper anaesthesia. The anaesthetist watches that
number and adjusts two drug pumps: propofol, which keeps the patient asleep, and
remifentanil, a painkiller.

The number reacts late. A dose given now shows up in the brain signal a minute or two
later, so the anaesthetist is always steering with a delay. A model that could say
*where the patient is heading* would be genuinely useful.

So: given 30 seconds of recent brain state and the drug history, plus the doses that
were actually given next, how well can the next five minutes be predicted?

The specific idea I wanted to test is a **world model** in the
[JEPA](https://arxiv.org/abs/2506.09985) style. Instead of predicting the raw future
signal, the model learns a compact internal state and is trained to predict *its own
future internal state*. The hope is that this forces it to learn how the patient's
brain actually responds to drugs, rather than how to smooth a curve.

---

## What I found

All numbers below are from the medium-scale run: **49 validation patients**, two
training seeds, five-minute forecasts that run free (the model sees the state history
once and then feeds on its own predictions). The held-out test patients have never been
scored, because the results did not justify opening them.

**Five minutes ahead, the model clearly beats the simple rules.**
Its average BIS error is 5.10 points, against 6.60 for "nothing changes" and 6.36 for
"average of the last 30 seconds" — gains of 1.50 and 1.27 points, and both intervals
stay clear of zero.

**One minute ahead, it does not.**
At 60 seconds the model is at 3.94 and plain averaging is at 3.92. That was the headline
I had declared in advance, and it came out a tie.

**The world-model objective added nothing over simpler training.**
A plain supervised model (5.08) and an autoencoder (5.05) match or slightly beat JEPA
(5.10) at five minutes. Every interval for those comparisons crosses zero. The
pharmacokinetic penalty, which pushes predictions to obey the pump's own drug equation,
changed the BIS error by 0.02 points.

**The EEG itself does carry real information.**
Take the spectrum away and the model's picture of the brain signal gets much worse:
0.95 dB for the supervised pair, 0.79 dB for the JEPA pair, both intervals clear of
zero. Those are the cleanest positive results in the whole study. For the BIS number
alone, the gain from EEG is smaller and uncertain.

**Planned doses help the pump states, not the brain.**
Hiding the upcoming doses more than doubles the error on the pump's own concentration
estimates (propofol 0.13 → 0.30 µg/mL, remifentanil 0.16 → 0.48 ng/mL), which is no
surprise since those are nearly a function of the doses. The effect on BIS is 0.19
points and uncertain.

![Five-minute comparisons with intervals](results/figures/paired_effects_300s.png)

*Each row is one planned comparison. Points left of zero favour the second model. The
bars are 99.8% intervals, widened because 25 comparisons were planned at once.*

Full tables: **[results/results.md](results/results.md)**. Raw per-patient scores and
every interval are in [`results/`](results/).

### How to read this honestly

The model is doing something real at five minutes, but it is not doing the thing I
built it for. A cheaper model reaches the same place, so nothing here shows that the
JEPA objective learned drug response. Two other cautions matter:

- The validation patients chose the checkpoints, so these numbers are optimistic by
  construction. Only the untouched test set could confirm them.
- Refreshing the model with real observations at every step drops the five-minute error
  from 5.10 to 3.12. That gap is error piling up as the model feeds on itself, and it
  is the main thing a better model would have to fix.

---

## How the pipeline works

Every step below runs from `run.py`. Nothing is hand-edited along the way.

### 1. Choosing patients

VitalDB publishes thousands of surgical recordings. A case is kept only if it has all
of: the frontal EEG waveform, the BIS monitor with its quality index, and both drug
pumps reporting target, rate and concentration. It also has to be general anaesthesia
with a recorded body weight, and use exactly one remifentanil formulation, since the
two formulations convert differently.

Patients are split roughly 70/15/15 into training, validation and test **before any
outcome is looked at**, by hashing the patient id with a fixed seed. Repeat operations
on the same patient stay on the same side, so nothing leaks between splits. The run
reported here capped the cohort at 480 cases to fit one GPU session.

### 2. Cleaning the signals

Everything is placed on a one-second grid. A value is carried forward from the past
only, never backwards from the future, and it expires: BIS after 10 seconds, pump
values after 3. Missing stays missing, and is marked as missing rather than filled in.

The EEG waveform is turned into a spectrum — how much power sits at each frequency —
using 2-second windows, one per second, and 90 frequency bins from 0.5 to 45 Hz.
A second of EEG is thrown away if the signal is flat, clipped, above 500 µV, or if the
monitor's own quality index is under 80.

Some recordings are not pure intravenous anaesthesia. Any stretch within five minutes of
detected anaesthetic gas is dropped, as is any stretch with a third sedative running.
These are study rules for building a clean cohort, not clinical thresholds.

### 3. Building the blocks

The cleaned second-by-second data is folded into **10-second blocks**. Each block holds
97 numbers: 7 monitor values (BIS, two EEG summaries, and each drug's plasma and
effect-site concentration) and the 90-bin average spectrum. Each block also carries the
4 control values — each drug's target and delivered rate — averaged over the block.

A forecast window is then 3 valid blocks of history and 30 valid blocks of future: 30
seconds to look back on, 5 minutes to predict. A window is only used when every block in
it passed every check, so the model is always scored on clean stretches. In this run
that gave 13,767 training windows from 253 patients and 3,324 validation windows from
49 patients.

### 4. The model

```
30 s of observed state  ─┐
patient age, sex, etc.  ─┴──► encoder ──► z₀  (a 64-number internal state)

z₀ + 30 min of drug history + the next 10 s of doses ──► z₁ ──► ... ──► z₃₀
                                                         │
                                        each zₜ ──► the state 10 s later
```

The encoder is a small recurrent network (GRU) that reads the state history; a second
one summarises 30 minutes of past dosing. The internal state is then stepped forward one
10-second block at a time, each step told what the pumps are about to do. A small
decoder turns every step into a full predicted block — BIS, the other monitor values and
the whole spectrum.

Crucially, the model is trained on the forecast it will actually be asked for: it runs
free for all 30 steps from the first epoch, never peeking at the real values in between.

### 5. The nine conditions

The point of the experiment is the comparison, so every variant shares the same
windows, the same loss on observed values and the same training budget.

| Condition | What it tests |
|---|---|
| Nothing changes | Can repeating the last value explain the performance? |
| Average of the last 30 s | Can smoothing explain it? |
| Supervised, no EEG spectra | How far do the monitor numbers alone get you? |
| Supervised, with EEG | What does the spectrum add? |
| Autoencoder | Does ordinary reconstruction learn the same state? |
| JEPA | Does predicting your own future state help? |
| JEPA, no EEG spectra | Does the spectrum still matter inside JEPA? |
| JEPA, no planned doses | What do the upcoming doses add? |
| JEPA + pump equation | Does forcing the drug equation help the brain forecast? |

JEPA adds two things on top of the shared loss: it matches each predicted internal state
against a slowly-updated copy of the encoder reading the real future, and it penalises
internal states that barely vary between patients. The pump-equation variant adds a
check that the predicted drug concentrations obey an equilibration curve fitted on
training data only.

### 6. Scoring

Six measures at 10, 30, 60 and 300 seconds: BIS error and agreement, both drugs'
effect-site errors, and two measures of the spectrum. Everything is averaged **within a
patient first**, so a patient with many windows does not count more than one with few.

The comparisons were fixed before the run: 25 of them, each with a required size of
improvement (0.5 BIS points against the simple rules, 0.2 between models, 0.1 dB on the
spectrum). Intervals come from resampling patients 20,000 times, widened for the fact
that 25 comparisons were planned at once. A result only counts if the whole interval
clears the margin and both seeds agree.

---

## Running it

```bash
pip install -r requirements.txt

python run.py prepare     # download VitalDB, clean it, build the windows
python run.py train       # fit the seven learned models, both seeds
python run.py evaluate    # per-patient metrics and the comparison family
python run.py export jepa --format onnx
```

`prepare` downloads several hundred recordings and writes one HDF5 file, so give it
disk space and time. `train` wants a GPU; the run here took about four hours on one.
Everything lands in `runs/medium/`, which is not committed. Pass `--cache` to `prepare`
if you already have `.vital` files locally.

The export wraps the free-running forecast as plain tensors in, forecast out, so it can
be loaded without this repository:

```python
import torch
model = torch.jit.load("runs/medium/jepa_s2027.pt")
forecast = model(state, drug_history, future_actions, context)  # (batch, 30, 97)
```

## What is in here

```
eeg_world_model/
  config.py     settings and the nine conditions
  data.py       VitalDB download, cleaning, 10-second blocks, windows
  dataset.py    training-only scaling, the fitted pump equation, the torch dataset
  model.py      encoders, the recurrent rollout, the decoder
  train.py      losses and the training loop
  evaluate.py   per-patient metrics and the frozen comparison family
  export.py     TorchScript and ONNX
run.py          prepare | train | evaluate | export
notebooks/      the four Colab notebooks this grew out of, in order
results/        the numbers from the run, the figures, and results.md
```

The notebooks are kept as they ran, outputs and all. `04_medium_scale_screening.ipynb`
is the one that produced the results above; the package is that notebook reorganised, so
the science is the same and the file layout is not.

## Limits worth stating

- BIS is computed from the EEG, so predicting it from the EEG is not independent
  evidence about consciousness.
- The drug concentrations are the pump's own model of the patient, not measurements of
  blood or brain.
- The model is told the doses that were actually given. It cannot answer what would have
  happened under different dosing, and it is not a controller.
- One hospital, one monitor, a cohort filtered by engineering rules. Nothing here has
  been tried on another hospital's data.
- Two seeds and one development split. Wide intervals mean inconclusive, not equal.

## Data

The recordings come from the VitalDB open dataset, released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the conditions set out
in its [data use agreement](https://vitaldb.net/dataset) — in particular, no attempt to
re-identify anyone. **No patient data is stored in this repository**; `run.py prepare`
downloads it from VitalDB's public API, and the processed files are git-ignored.

> Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity
> multi-parameter vital signs database in surgical patients. *Scientific Data* 9, 279
> (2022). https://doi.org/10.1038/s41597-022-01411-5

## Not for clinical use

This is a research experiment on retrospective data. It is not a medical device, it has
not been validated on held-out or external patients, and nothing here should be used to
make decisions about a patient's care.
