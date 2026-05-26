"""
Step 4 — Picard ICA
(Osanai §Methods spirit: independent component analysis to extract IC-EMG)

Algorithm: Picard (orthogonal, extended) — confirmed to find IC-EMG on this data.
Extended infomax was tested and failed to converge to the EMG component on this
single-shank Neuropixels recording; Picard converges reliably.

Key choices:
  - ICA fitted on first fit_duration_s of data, downsampled by ds_factor for speed.
  - Unmixing matrix applied to full-resolution data for IC time series.
  - No PCA dimensionality reduction — all clean subsampled channels enter directly.
"""

import numpy as np
from scipy.linalg import pinv
from picard import picard


def run_ica(
    data: np.ndarray,
    fs: int,
    fit_duration_s: float = 3600.0,
    ds_factor: int = 10,
) -> tuple:
    """
    Fit Picard ICA on first fit_duration_s seconds (downsampled); apply to full data.

    Parameters
    ----------
    data           : (n_channels, n_samples) µV, clean subsampled channels
    fs             : sampling rate (Hz)
    fit_duration_s : seconds of data used for ICA fitting (default 3600 = 1 hour)
    ds_factor      : downsample factor for ICA fitting (default 10 -> 200 Hz effective)

    Returns
    -------
    mixing_full  : (n_channels, n_components) float32 — normalised mixing matrix
    ic_signals   : (n_components, n_samples) float32 — IC time series over full window
    """
    n_ch, n_samp = data.shape
    fit_samples  = min(int(fit_duration_s * fs), n_samp)

    data_fit = data[:, :fit_samples:ds_factor]
    fs_fit   = fs / ds_factor

    print(f"[Step 4] Picard ICA")
    print(f"         Algorithm    : Picard (ortho=True, extended=True)")
    print(f"         n_channels   : {n_ch}")
    print(f"         Fit epoch    : {fit_samples / fs / 60:.1f} min  "
          f"downsampled x{ds_factor} -> {data_fit.shape[1]} samples @ {fs_fit:.0f} Hz")
    print(f"         Fitting ...")

    K, W, Y = picard(
        data_fit,
        ortho=True,
        extended=True,
        centering=True,
        max_iter=500,
        tol=1e-5,
        random_state=42,
        verbose=False,
    )

    # Full unmixing matrix in channel space: W_full = W @ K  (n_ch x n_ch)
    W_full = W @ K                                    # (n_ch, n_ch)
    A      = pinv(W_full).astype(np.float32)          # (n_ch, n_ch) mixing matrix

    # Apply unmixing to full-resolution data
    ic_signals = (W_full @ data).astype(np.float32)   # (n_ch, n_samp)

    print(f"[Step 4] Done.  IC signals: {ic_signals.shape}  |  "
          f"mixing matrix: {A.shape}")
    return A, W_full.astype(np.float32), ic_signals
