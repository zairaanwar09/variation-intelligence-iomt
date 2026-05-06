from pathlib import Path
import numpy as np
import pandas as pd

LABEL_NAMES = {0: "Normal", 1: "Abnormal", 2: "Attack"}

SOURCE_FILES = [
    ("device_anomaly_drift_dataset.csv", "abnormal"),
    ("device_anomaly_frozen_dataset(2).csv", "abnormal"),
    ("device_anomaly_noise_mixed_correct.csv", "abnormal"),
    ("attack_fdi_dataset.csv", "attack"),
    ("attack_replay_dataset.csv", "attack"),
    ("attack_selective_forwarding_dataset.csv", "attack"),
    ("temporal_attack_dataset.csv", "attack"),
]

EXPANDED_FILE = "expanded_dataset.csv"


def _to_3class_labels(raw_labels: pd.Series, kind: str) -> pd.Series:
    raw = pd.to_numeric(raw_labels, errors="coerce").fillna(0).astype(int)

    if kind == "expanded":
        # expanded_dataset.csv uses 0..4
        return np.where(raw == 0, 0, np.where(np.isin(raw, [1, 2]), 1, 2)).astype(int)

    if kind == "abnormal":
        # device anomaly files: 0 normal, 1 abnormal/fault
        return np.where(raw == 0, 0, 1).astype(int)

    if kind == "attack":
        # attack files: 0 normal, 1 attack
        return np.where(raw == 0, 0, 2).astype(int)

    return raw.astype(int)


def _load_one(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"time", "pulse", "spo2", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    out = df[["time", "pulse", "spo2", "label"]].copy()
    out["time"] = pd.to_datetime(out["time"], errors="coerce", utc=True)
    out["pulse"] = pd.to_numeric(out["pulse"], errors="coerce")
    out["spo2"] = pd.to_numeric(out["spo2"], errors="coerce")
    out["label"] = _to_3class_labels(out["label"], kind)
    out["source"] = path.stem
    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)

    df = df.dropna(subset=["pulse", "spo2"]).copy()
    df = df.drop_duplicates()

    # Keep reasonable physiological ranges
    df = df[(df["pulse"] > 0) & (df["pulse"] < 300)]
    df = df[(df["spo2"] > 0) & (df["spo2"] <= 100)]

    # Reset index only; keep source groups intact
    df = df.reset_index(drop=True)

    print(f"\n Cleaned: {before} → {len(df)} rows  ({before - len(df)} removed)")
    return df


def load_and_merge(data_dir="data", prefer_expanded=False) -> pd.DataFrame:
    """
    If prefer_expanded=True and expanded_dataset.csv exists, it is used.
    Otherwise, the source datasets are merged.
    """
    data_dir = Path(data_dir)

    expanded_path = data_dir / EXPANDED_FILE
    if prefer_expanded and expanded_path.exists():
        print(f"\n Loading merged dataset: {expanded_path.name}")
        df = _load_one(expanded_path, "expanded")
        return clean_data(df)

    print("\n Loading and merging source datasets ...")
    parts = []

    for fname, kind in SOURCE_FILES:
        p = data_dir / fname
        if p.exists():
            parts.append(_load_one(p, kind))
        else:
            print(f"  [skip] {fname} not found")

    if not parts:
        raise FileNotFoundError("No input CSV files found in the data folder.")

    df = pd.concat(parts, ignore_index=True)
    return clean_data(df)