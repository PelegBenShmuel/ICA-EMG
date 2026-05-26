"""
Step 1 — Load & Preprocess  (Osanai §Methods: "LFP data acquisition and preprocessing")

Pipeline:
    .lf.bin (SpikeGLX, ~2500 Hz)
        → voltage-scale to µV           (SpikeInterface return_scaled=True)
        → band-pass 0.1–500 Hz          (Osanai: "0.1–500 Hz Butterworth")
        → resample to 2 kHz             (Osanai: "resampled to 2000 Hz")
        → notch filter 50 Hz + harmonics (power-line noise visible in PSD at 50 & 150 Hz)
"""

import numpy as np
from math import gcd
from pathlib import Path

import spikeinterface.extractors as se
from scipy.signal import butter, sosfiltfilt, resample_poly, iirnotch, filtfilt


def load_and_preprocess(
    bin_path: str,
    meta_path: str,
    t_start_s: float = 0.0,
    duration_s: float = 1800.0,
    target_fs: int = 2000,
    channel_ids: list = None,
) -> tuple:
    """
    Load a time window from a SpikeGLX .lf.bin file; return preprocessed LFP.

    Osanai §Methods: data loaded via SpikeInterface, scaled to µV, band-pass filtered
    0.1–500 Hz (4-pole Butterworth, zero-phase), resampled to 2000 Hz.

    Parameters
    ----------
    bin_path, meta_path : paths to .lf.bin and .lf.meta
    t_start_s           : start of analysis window (s into the file)
    duration_s          : window length (s); default 1800 = 30 min for development
    target_fs           : resample target (Hz); Osanai uses 2000
    channel_ids         : list of channel IDs to load (from step 2 geometry); if None,
                          loads all channels (expensive — always pass retained IDs)

    Returns
    -------
    data        : float32 (n_channels, n_samples) in µV at target_fs
    target_fs   : int
    channel_ids : list[str]  sync channel already excluded
    """
    bin_path = Path(bin_path)
    folder      = bin_path.parent
    stream_name = _infer_stream_name(bin_path)

    print(f"[Step 1] Reading stream '{stream_name}' from {folder}")
    # load_sync_channel=False → SpikeInterface drops the 385th sync channel automatically
    recording = se.read_spikeglx(folder, stream_name=stream_name, load_sync_channel=False)

    native_fs = recording.get_sampling_frequency()
    n_total   = recording.get_num_samples()
    print(f"         Native Fs={native_fs:.2f} Hz  |  "
          f"recording = {n_total / native_fs / 3600:.2f} h  ({n_total} samples)")

    # Clamp window to available data
    start_frame = int(t_start_s * native_fs)
    end_frame   = min(start_frame + int(duration_s * native_fs), n_total)
    actual_dur  = (end_frame - start_frame) / native_fs
    print(f"         Window: {t_start_s:.1f} s – {t_start_s + actual_dur:.1f} s "
          f"({actual_dur / 60:.1f} min)")

    if channel_ids is None:
        channel_ids = list(recording.get_channel_ids())

    n_load = len(channel_ids)
    mem_gb = n_load * (end_frame - start_frame) * 4 / 1e9
    print(f"         Loading {n_load} channels  (~{mem_gb:.2f} GB float32) …")

    # return_scaled=True → SpikeInterface applies the gain from the meta file → µV
    # Osanai §Methods: "signals converted to µV using manufacturer gain factors"
    # Pass channel_ids to avoid loading all 384 channels at once
    raw_uv = recording.get_traces(
        start_frame=start_frame,
        end_frame=end_frame,
        channel_ids=channel_ids,
        return_scaled=True,
    ).T.astype(np.float32)                         # (n_channels, n_samples)

    print(f"         {raw_uv.shape[0]} channels × {raw_uv.shape[1]} samples loaded")

    # --- Band-pass 0.1–500 Hz  (Osanai §Methods) ---
    print("[Step 1] Band-pass filtering 0.1–500 Hz …")
    sos      = butter(4, [0.1, 500.0], btype="bandpass", fs=native_fs, output="sos")
    data_bp  = sosfiltfilt(sos, raw_uv, axis=1).astype(np.float32)
    del raw_uv

    # --- Resample to target_fs  (Osanai §Methods: "resampled to 2000 Hz") ---
    print(f"[Step 1] Resampling {native_fs:.2f} Hz → {target_fs} Hz …")
    g    = gcd(int(round(native_fs)), target_fs)
    up   = target_fs // g
    down = int(round(native_fs)) // g
    data_rs = resample_poly(data_bp, up, down, axis=1).astype(np.float32)
    del data_bp

    # --- Notch filters: 50 Hz + harmonics (power-line noise) ---
    # Applied after resampling so we work at the exact known target_fs.
    # Q=30 gives a narrow notch (~1.7 Hz bandwidth) — removes the spike without
    # distorting adjacent frequencies.
    line_freq = 50.0
    bp_high   = 500.0   # matches the bandpass cutoff — no point notching above this
    harmonics = [line_freq * k for k in range(1, int(bp_high / line_freq) + 1)
                 if line_freq * k < bp_high]   # 50, 100, 150, 200, 250, 300, 350, 400, 450 Hz
    print(f"[Step 1] Notch filtering at {[int(h) for h in harmonics]} Hz (Q=30) …")
    data_notch = data_rs
    for f0 in harmonics:
        b, a = iirnotch(f0, Q=30, fs=target_fs)
        data_notch = filtfilt(b, a, data_notch, axis=1).astype(np.float32)
    del data_rs

    print(f"[Step 1] Done.  Output: {data_notch.shape}  "
          f"({data_notch.shape[1] / target_fs / 60:.1f} min @ {target_fs} Hz)")
    return data_notch, target_fs, channel_ids


def _infer_stream_name(bin_path: Path) -> str:
    """
    Extract SpikeInterface stream name from a SpikeGLX filename.
    e.g. session_g0_t0.imec0.lf.bin  →  'imec0.lf'
    """
    stem   = bin_path.stem          # drop .bin
    parts  = stem.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])  # 'imec0.lf'
    raise ValueError(f"Cannot infer stream name from: {bin_path.name}")
