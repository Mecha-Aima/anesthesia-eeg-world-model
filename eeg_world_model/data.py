"""Turn public VitalDB recordings into aligned 10-second blocks and forecast windows.

No patient data is stored in this repository; this module downloads it on demand.
"""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import vitaldb
from scipy import ndimage

from .config import BOUNDS, GASES, Config

CASES_URL = "https://api.vitaldb.net/cases"
TRACKS_URL = "https://api.vitaldb.net/trks"
VITAL_URL = "https://api.vitaldb.net/1.0.1/{caseid}.vital"


def split_subjects(subjects, cfg: Config) -> dict[int, str]:
    """Assign every subject to train, val or test by a fixed hash, before any outcome is seen."""
    ordered = sorted({int(s) for s in subjects}, key=lambda s: hashlib.sha256(
        json.dumps([cfg.split_seed, s], sort_keys=True).encode()).hexdigest())
    n_train = int(cfg.splits["train"] * len(ordered))
    n_val = int(cfg.splits["val"] * len(ordered))
    return {s: "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for i, s in enumerate(ordered)}


def select_cases(clinical: pd.DataFrame, tracks: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Keep general-anaesthesia cases that carry every track the model needs, then cap the cohort."""
    by_case = tracks.groupby("caseid").tname.agg(set).to_dict()
    splits = split_subjects(clinical.subjectid.dropna(), cfg)
    rows = []
    for row in clinical.dropna(subset=["subjectid"]).itertuples():
        names = by_case.get(row.caseid, set())
        families = [f for f in ["RFTN20", "RFTN50"] if f"Orchestra/{f}_CE" in names]
        if len(families) != 1:
            continue
        required = {"BIS/BIS", "BIS/SQI", "BIS/EEG1_WAV"} | {
            f"Orchestra/{f}_{s}" for f in ["PPF20", families[0]] for s in ["CP", "CE", "CT", "RATE"]}
        if required <= names and str(row.ane_type).lower() == "general" \
                and np.isfinite(row.weight) and row.weight > 0:
            rows.append(dict(caseid=int(row.caseid), subjectid=int(row.subjectid),
                             family=families[0], split=splits[int(row.subjectid)]))
    selected = pd.DataFrame(rows)
    selected = selected[~selected.caseid.isin(cfg.excluded_cases)]
    if cfg.case_limit:
        pieces = []
        for split, fraction in cfg.splits.items():
            part = selected[selected.split == split].copy()
            part["rank"] = part.subjectid.map(lambda s: hashlib.sha256(
                json.dumps(["pilot_sample", cfg.split_seed, int(s)]).encode()).hexdigest())
            pieces.append(part.sort_values(["rank", "caseid"]).head(round(cfg.case_limit * fraction)))
        selected = pd.concat(pieces).drop(columns="rank")
    return selected.reset_index(drop=True)


def hold(times, values, grid: np.ndarray, expiry: float) -> np.ndarray:
    """Carry the latest past value onto a one-second grid and expire it after `expiry` seconds."""
    t, v = np.asarray(times), np.asarray(values)
    keep = np.isfinite(t)
    t, v = t[keep], v[keep]
    if not len(t):
        return np.full(len(grid), np.nan, np.float32)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    i = np.searchsorted(t, grid, side="right") - 1
    out = v[np.maximum(i, 0)].astype(np.float32)
    out[(i < 0) | (grid - t[np.maximum(i, 0)] > expiry)] = np.nan
    return out


def unit_key(unit: str) -> str:
    """Normalise a track's unit string so spellings like µg/mL and mcg/ml compare equal."""
    return unit.replace("µ", "u").replace("μ", "u").replace("mcg", "ug").replace("hr", "h").replace(" ", "").lower()


def load_case(caseid: int, family: str, track_names: set[str], cache: Path | None):
    """Open one VitalDB recording, from a local cache when it is already there."""
    names = ["BIS/" + s for s in ["BIS", "SQI", "SR", "SEF", "EEG1_WAV"]]
    names += [f"Orchestra/{f}_{s}" for f in ["PPF20", family] for s in ["CP", "CE", "CT", "RATE"]]
    names += ["Primus/" + s for s in GASES] + ["Orchestra/DEX2_RATE", "Orchestra/DEX4_RATE"]
    names = sorted(set(names) & track_names)
    if cache is not None:
        local = cache / f"{caseid}.vital"
        if local.exists():
            vital = vitaldb.VitalFile(str(local), track_names=names)
            if set(names) <= set(vital.trks):
                return vital
    return vitaldb.VitalFile(VITAL_URL.format(caseid=caseid), track_names=names)


def preprocess(vital, row: pd.Series, family: str, cfg: Config) -> tuple[dict, dict]:
    """Build 10-second state, control and validity arrays for one case, plus its attrition audit."""
    seconds = int(np.floor(vital.dtend - vital.dtstart))
    assert 0 < seconds < 86400, "Unexpected duration"
    grid = np.arange(seconds + 1)

    def read(name: str, expiry: float, expected: str) -> np.ndarray:
        if name not in vital.trks:
            return np.full(len(grid), np.nan, np.float32)
        track = vital.trks[name]
        unit = unit_key(track.unit or expected)
        allowed = {unit_key(expected)} | ({"%"} if expected == "kPa" else set())
        assert unit in allowed, f"Unexpected unit for {name}: {unit}"
        return hold([r["dt"] - vital.dtstart for r in track.recs],
                    [r["val"] for r in track.recs], grid, expiry)

    bounds = np.array(BOUNDS)
    numeric = np.stack([read("BIS/" + s, 10, u) for s, u in [("BIS", ""), ("SR", "%"), ("SEF", "Hz")]] +
                       [read(f"Orchestra/{f}_{s}", 3, u) for f, u in
                        [("PPF20", "mcg/mL"), (family, "ng/mL")] for s in ["CP", "CE"]], axis=-1)
    numeric[(numeric < bounds[:, 0]) | (numeric > bounds[:, 1])] = np.nan
    actions = np.stack([read(f"Orchestra/{f}_{s}", 3, "mL/h" if s == "RATE" else u)
                        for f, u in [("PPF20", "mcg/mL"), (family, "ng/mL")] for s in ["CT", "RATE"]], axis=-1)
    actions[actions < 0] = np.nan
    actions[:, 1] *= 20 / (60 * row.weight)                                  # propofol mL/h -> mg/kg/min
    actions[:, 3] *= (50 if family == "RFTN50" else 20) / (60 * row.weight)  # remifentanil -> ug/kg/min

    track = vital.trks["BIS/EEG1_WAV"]
    assert track.srate == 128 and unit_key(track.unit or "uV") == "uv"
    wave = np.asarray(vital.get_track_samples("BIS/EEG1_WAV", 1 / 128)[:seconds * 128], np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(wave, 256)[::128]  # 2 s windows, 1 s hop
    clean = np.nan_to_num(frames)
    good = np.isfinite(frames).all(-1) & (np.abs(clean).max(-1) < 500) & (clean.std(-1) > .1)
    good &= (np.diff(clean, axis=-1) == 0).mean(-1) < .99
    hann = np.hanning(257)[:-1]
    psd = np.abs(np.fft.rfft(clean * hann, axis=-1)) ** 2 / (128 * (hann ** 2).sum())
    psd[:, 1:-1] *= 2
    spectra = np.full((seconds + 1, 90), np.nan, np.float32)
    spectra[2:len(frames) + 2] = 10 * np.log10(np.maximum(psd[:, 1:91], 1e-12))  # 0.5-45 Hz, dB
    quality = np.zeros(seconds + 1, bool)
    quality[2:len(frames) + 2] = good
    quality &= read("BIS/SQI", 10, "%") >= cfg.sqi
    spectra[~quality] = np.nan

    gas = {g: read("Primus/" + g, 15, "kPa" if "SEVO" in g or "DES" in g else
                   "mbar" if g == "PAMB_MBAR" else "" if g == "MAC" else "%") for g in GASES}
    known = np.isfinite(gas["MAC"]) & (np.isfinite(gas["FIN2O"]) | np.isfinite(gas["FEN2O"]))
    exposure = np.zeros(seconds + 1, bool)
    for name in GASES[:-1]:
        value = gas[name]
        if ("SEVO" in name or "DES" in name) and "Primus/" + name in vital.trks:
            if unit_key(vital.trks["Primus/" + name].unit or "kPa") == "kpa":
                value = np.divide(value * 100, gas["PAMB_MBAR"] / 10,
                                  out=np.full_like(value, np.nan), where=gas["PAMB_MBAR"] > 0)
            known &= np.isfinite(value)
        limit = .1 if "SEVO" in name or "DES" in name else .05 if name == "MAC" else 1.
        exposure |= np.isfinite(value) & (value > limit)
    exposure = ndimage.maximum_filter1d(exposure.astype(np.uint8), 2 * cfg.washout + 1).astype(bool)
    dex = np.zeros(seconds + 1, bool)
    for name in ["Orchestra/DEX2_RATE", "Orchestra/DEX4_RATE"]:
        if name in vital.trks:
            value = read(name, 10, "mL/h")
            dex |= ~np.isfinite(value) | (value > 0)

    complete = np.isfinite(numeric[:, [0, 3, 4, 5, 6]]).all(-1) & np.isfinite(actions).all(-1)
    valid = quality & complete & known & ~exposure & ~dex
    ends = np.arange(10, seconds + 1, 10)
    block_spectra = np.stack([spectra[t - 8:t + 1].mean(0) for t in ends])  # 9 windows inside the block
    block_actions = np.stack([actions[t - 10:t].mean(0) for t in ends])
    block_ok = np.array([valid[t - 10:t + 1].all() for t in ends])
    state = np.concatenate([numeric[ends], block_spectra], axis=-1).astype(np.float32)
    context = np.array([row.get(k, np.nan) for k in ["age", "height", "weight", "asa"]] +
                       [{"M": 0., "F": 1.}.get(row.get("sex"), np.nan)], np.float32)
    phase = np.where(ends < row.get("opstart", 0), 0, np.where(ends >= row.get("opend", np.inf), 2, 1))
    audit = dict(recording_s=seconds, usable_s=int(valid.sum()), eeg_valid_s=int(quality.sum()),
                 gas_known_s=int(known.sum()), exposed_s=int(exposure.sum()), dex_s=int(dex.sum()))
    varying = bool(np.any(np.nanstd(actions[:, [1, 3]], axis=0) > 1e-4))
    audit["eligible"] = bool(valid.sum() >= cfg.min_seconds and varying)
    arrays = dict(y=state, a=block_actions.astype(np.float32), valid=block_ok,
                  context=context, phase=phase.astype(np.int8), time=ends)
    return arrays, audit


def prepare(cfg: Config, cache: Path | None = None, splits: tuple[str, ...] = ("train", "val")) -> pd.DataFrame:
    """Download, preprocess and index every eligible case; writes cases.h5 and windows.csv."""
    cfg.out.mkdir(parents=True, exist_ok=True)
    clinical = pd.read_csv(CASES_URL)
    tracks = pd.read_csv(TRACKS_URL)
    selected = select_cases(clinical, tracks, cfg)
    selected.to_csv(cfg.out / "selected_cases.csv", index=False)
    track_names = tracks.groupby("caseid").tname.agg(set).to_dict()
    clinical = clinical.set_index("caseid")

    cohort, windows, failures = [], [], []
    with h5py.File(cfg.cases_file, "w") as store:
        for record in selected.itertuples(index=False):
            if record.split not in splits:
                continue
            caseid = int(record.caseid)
            try:
                vital = load_case(caseid, record.family, track_names[caseid], cache)
                arrays, audit = preprocess(vital, clinical.loc[caseid], record.family, cfg)
            except Exception as exc:
                failures.append(dict(caseid=caseid, reason=f"{type(exc).__name__}: {exc}"))
                continue
            entry = dict(caseid=caseid, subjectid=record.subjectid, split=record.split,
                         family=record.family, **audit)
            if audit["eligible"]:
                group = store.create_group(str(caseid))
                for key, value in arrays.items():
                    group.create_dataset(key, data=value)
                valid = arrays["valid"]
                anchors = [i for i in range(cfg.history - 1, len(valid) - cfg.steps)
                           if valid[i - cfg.history + 1:i + cfg.steps + 1].all()]
                entry["windows_before_cap"] = len(anchors)
                if cfg.window_cap and len(anchors) > cfg.window_cap:
                    anchors = np.asarray(anchors)[
                        np.linspace(0, len(anchors) - 1, cfg.window_cap).astype(int)]
                for i in anchors:
                    windows.append(dict(caseid=caseid, subjectid=record.subjectid, split=record.split,
                                        family=record.family, anchor=int(i),
                                        phase=int(arrays["phase"][i])))
                entry["windows"] = len(anchors)
            cohort.append(entry)

    pd.DataFrame(cohort).to_csv(cfg.out / "cohort.csv", index=False)
    pd.DataFrame(failures, columns=["caseid", "reason"]).to_csv(cfg.out / "failures.csv", index=False)
    assert not failures, "Resolve the listed download or unit failures; they are not clinical exclusions"
    index = pd.DataFrame(windows)
    assert len(index), "No eligible trajectories"
    index.to_csv(cfg.out / "windows.csv", index=False)
    return index
