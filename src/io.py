from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

META_COLS = ["participant_id", "group", "age", "sex", "mmse"]


def read_participants(raw_dir: Path, cfg: dict) -> pd.DataFrame:
    """Read participants.tsv with standard column names."""
    df = pd.read_csv(raw_dir / "participants.tsv", sep="\t")
    expected = {"participant_id", "Gender", "Age", "Group", "MMSE"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"participants.tsv lacks columns {missing}; found {list(df.columns)}")
    codes = cfg["dataset"]["group_codes"]
    unknown = set(df["Group"]) - set(codes)
    if unknown:
        raise ValueError(f"Unknown group codes {unknown}")
    out = pd.DataFrame({
        "participant_id": df["participant_id"].astype(str),
        "group": df["Group"].map(codes),
        "age": pd.to_numeric(df["Age"], errors="coerce"),
        "sex": df["Gender"].astype(str),
        "mmse": pd.to_numeric(df["MMSE"], errors="coerce"),
    })
    order = cfg["dataset"]["group_order"]
    out["group"] = pd.Categorical(out["group"], categories=order, ordered=True)
    return out


def eeg_path(raw_dir: Path, pid: str, source: str) -> Path:
    """Path to the EEG file of one participant ('raw' or 'deriv')."""
    base = raw_dir / "derivatives" if source == "deriv" else raw_dir
    return base / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"


def read_eeg(raw_dir: Path, pid: str, source: str, cfg: dict) -> mne.io.BaseRaw:
    """Load one recording (in volts) with the 19 scalp channels."""
    raw = mne.io.read_raw_eeglab(eeg_path(raw_dir, pid, source), preload=True, verbose="ERROR")
    chans = cfg["channels"]
    missing = [c for c in chans if c not in raw.ch_names]
    if missing:
        raise ValueError(f"{pid} ({source}) lacks channels {missing}; has {raw.ch_names}")
    raw.pick(chans)
    raw.reorder_channels(chans)
    if not np.isclose(raw.info["sfreq"], cfg["fs"]):
        raise ValueError(f"{pid}: fs={raw.info['sfreq']} != {cfg['fs']}")
    return raw


def montage_info(cfg: dict) -> mne.Info:
    """MNE info with the 10-20 montage, for topomaps."""
    names = [cfg["rename_for_montage"].get(c, c) for c in cfg["channels"]]
    info = mne.create_info(names, cfg["fs"], ch_types="eeg")
    info.set_montage(cfg["montage"])
    return info
