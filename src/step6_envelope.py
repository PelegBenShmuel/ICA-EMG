"""
Step 6 — IC-EMG Amplitude Envelope
(Osanai §Methods: "EMG envelope computation")

Osanai §Methods:
  "The IC-EMG signal was bandpass-filtered to 50–500 Hz (zero-phase, 4-pole Butterworth),
   then the root-mean-square amplitude was computed in 100 ms non-overlapping windows
   and z-scored across the recording."
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def compute_envelope(
    ic_emg: np.ndarray,
    fs: int,
    bp_low:        float = 50.0,
    bp_high:       float = 500.0,
    rms_window_s:  float = 0.1,
) -> tuple:
    """
    50–500 Hz bandpass → RMS in 100 ms windows → z-score.

    Parameters
    ----------
    ic_emg       : (n_samples,) raw IC-EMG time series
    fs           : sampling rate (Hz)
    bp_low/high  : bandpass edges in Hz (Osanai: 50–500)
    rms_window_s : RMS window length in seconds (Osanai: 0.1 s = 100 ms)

    Returns
    -------
    envelope    : (n_windows,) float32 — z-scored RMS envelope
    envelope_fs : float — effective sampling rate of the envelope (Hz)
    """
    # Zero-phase bandpass (sosfiltfilt = forward-backward, no phase shift)
    # Osanai §Methods: "zero-phase forward-backward Butterworth filter"
    sos      = butter(4, [bp_low, bp_high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, ic_emg)

    # RMS in non-overlapping 100 ms windows (Osanai §Methods)
    win_samp = int(rms_window_s * fs)
    n_win    = len(filtered) // win_samp
    trimmed  = filtered[:n_win * win_samp].reshape(n_win, win_samp)
    rms      = np.sqrt(np.mean(trimmed ** 2, axis=1)).astype(np.float32)

    # Z-score across the recording (Osanai §Methods)
    mu  = rms.mean()
    std = rms.std()
    envelope = (((rms - mu) / std) if std > 0 else (rms - mu)).astype(np.float32)

    envelope_fs = 1.0 / rms_window_s

    print(f"[Step 6] Envelope: {n_win} windows × {rms_window_s * 1000:.0f} ms  "
          f"({n_win * rms_window_s:.1f} s)  @ {envelope_fs:.1f} Hz  "
          f"|  z-score: mean={envelope.mean():.3f}, std={envelope.std():.3f}")

    return envelope, envelope_fs
