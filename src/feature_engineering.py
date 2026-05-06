import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.signal import find_peaks

def create_features(df):
    df = df.copy()

    # Convert numeric safely
    df["pulse"] = pd.to_numeric(df["pulse"], errors="coerce")
    df["spo2"] = pd.to_numeric(df["spo2"], errors="coerce")

    # Basic rolling features
    df["pulse_mean"] = df["pulse"].rolling(5).mean()
    df["pulse_std"] = df["pulse"].rolling(5).std()
    df["spo2_mean"] = df["spo2"].rolling(5).mean()
    df["spo2_std"] = df["spo2"].rolling(5).std()

    df["pulse_min"] = df["pulse"].rolling(5).min()
    df["pulse_max"] = df["pulse"].rolling(5).max()
    df["pulse_range"] = df["pulse_max"] - df["pulse_min"]

    # Safe z-score
    sigma = df["pulse"].std()
    sigma = sigma if sigma > 1e-5 else 1
    df["pulse_z"] = (df["pulse"] - df["pulse"].mean()) / sigma

    # Differences
    df["pulse_diff"] = df["pulse"].diff()
    df["spo2_diff"] = df["spo2"].diff()

    # Entropy
    def safe_entropy(x):
        hist = np.histogram(x, bins=5)[0] + 1
        return entropy(hist)

    df["pulse_entropy"] = df["pulse"].rolling(10).apply(safe_entropy)

    # Peaks
    peaks, _ = find_peaks(df["pulse"].fillna(0))
    df["peak_flag"] = 0
    df.loc[peaks, "peak_flag"] = 1

    # Correlation
    df["corr"] = df["pulse"].rolling(10).corr(df["spo2"])

    # Cleaning
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # IMPORTANT: REMOVE NON-NUMERIC COLUMNS
    numeric_df = df.select_dtypes(include=[np.number])

    print(f"\n Features created: {numeric_df.shape[1]-1} features | {len(numeric_df)} samples")

    return numeric_df