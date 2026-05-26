"""
Step 8 — Save Outputs
(Osanai §Methods: "data availability — IC-EMG signal archived for cross-validation")

Saved files (all under results_dir):
  IC_EMG_signal.npy       — (n_samples,)  float32  raw IC-EMG time series  @ fs Hz
  IC_EMG_weights.npy      — (n_channels,) float32  normalised mixing-column weight vector
  IC_EMG_unmixing_row.npy — (n_channels,) float32  unmixing row — dot with preprocessed data to get IC-EMG
  IC_EMG_envelope.npy     — (n_windows,)  float32  z-scored RMS envelope  @ envelope_fs Hz
  IC_EMG_metadata.csv     — per-component statistics table for all ICs
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List


def save_outputs(
    ic_emg_signal:   np.ndarray,   # (n_samples,)
    ic_emg_weights:  np.ndarray,   # (n_channels,) normalised mixing column
    ic_emg_unmixing: np.ndarray,   # (n_channels,) unmixing row — dot with data to extract IC-EMG
    envelope:        np.ndarray,   # (n_windows,)
    fs:              int,
    envelope_fs:     float,
    emg_idx:         int,
    ic_stats:        list,         # List[ICStats]
    results_dir:     Path,
) -> None:
    """
    Write IC-EMG outputs to disk.

    Osanai: outputs archived for Stage 2 (sleep scoring, Watson et al. 2016)
    cross-validation and for reproducibility.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    np.save(results_dir / "IC_EMG_signal.npy",       ic_emg_signal.astype(np.float32))
    np.save(results_dir / "IC_EMG_weights.npy",      ic_emg_weights.astype(np.float32))
    np.save(results_dir / "IC_EMG_unmixing_row.npy", ic_emg_unmixing.astype(np.float32))
    np.save(results_dir / "IC_EMG_envelope.npy",     envelope.astype(np.float32))

    print(f"[Step 8] IC_EMG_signal.npy       — {ic_emg_signal.shape}  @ {fs} Hz")
    print(f"[Step 8] IC_EMG_weights.npy      — {ic_emg_weights.shape}")
    print(f"[Step 8] IC_EMG_unmixing_row.npy — {ic_emg_unmixing.shape}")
    print(f"[Step 8] IC_EMG_envelope.npy     — {envelope.shape}  @ {envelope_fs:.1f} Hz")

    # Metadata CSV: one row per IC with all statistics
    rows = [
        {
            "ic_index":               s.index,
            "weight_mean":            s.weight_mean,
            "weight_sd":              s.weight_sd,
            "amplitude_ratio":        s.amplitude_ratio,
            "psd_peak_hz":            s.psd_peak_hz,
            "psd_peak_in_emg_band":   s.psd_peak_in_emg_band,
            "is_emg_candidate":       s.is_emg_candidate,
            "selected_as_ic_emg":     (s.index == emg_idx),
        }
        for s in ic_stats
    ]
    df = pd.DataFrame(rows)
    csv_path = results_dir / "IC_EMG_metadata.csv"
    df.to_csv(csv_path, index=False)
    print(f"[Step 8] IC_EMG_metadata.csv — {len(df)} components")
    print(f"[Step 8] All outputs saved to: {results_dir}")
