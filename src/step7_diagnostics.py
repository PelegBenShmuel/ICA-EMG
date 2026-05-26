"""
Step 7 — Diagnostics & Quality Report
(Osanai §Methods: Extended Data figures + quality verification)

This is the most important step for verifying that Stage 1 succeeded.

Five figure panels (one combined PNG):
  A. All IC weight distributions overlaid; IC-EMG highlighted in red.
     Osanai: IC-EMG weight vector should be visually flat across all channels
     and uniform across all 4 shanks.
  B. PSD of all ICs; IC-EMG highlighted.
     Osanai: IC-EMG must have a spectral peak in 100–200 Hz.
  C. Raw IC-EMG trace (first 60 s) + RMS envelope overlaid.
  D. IC-EMG back-projection across channels coloured by variance —
     mapped onto probe geometry to verify cross-shank uniformity.
     Osanai: "back-projected EMG amplitude should be roughly uniform
     across recording sites on all shanks."
     Also shows cleaned LFP (IC-EMG removed) on a representative channel.
  E. Scatter of all ICs in (weight mean, weight SD) space, coloured by
     amplitude ratio. IC-EMG should sit at low SD, moderate mean.

Printed quality summary:
  - IC-EMG index, weight SD, PSD peak, amplitude ratio
  - Number of uniform ICs (flag if > 1 → revisit Steps 2–3)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch
from typing import List


def run_diagnostics(
    ic_signals:  np.ndarray,   # (n_comp, n_samples)
    mixing:      np.ndarray,   # (n_channels, n_components)
    emg_idx:     int,
    ic_stats:    list,         # List[ICStats] from step5
    data_clean:  np.ndarray,   # (n_channels, n_samples) µV
    channel_ids: list,
    positions:   np.ndarray,   # (n_retained, 2) µm  [x, y]
    shank_labels: np.ndarray,  # (n_retained,) int  shank index per channel
    fs:          int,
    envelope:    np.ndarray,   # (n_windows,) pre-computed z-scored RMS envelope
    envelope_fs: float,
    figures_dir: Path,
    welch_window_s:  float = 0.25,
    welch_overlap_s: float = 0.15,
    weight_sd_threshold: float = 0.1,
):
    """
    Generate the 5-panel diagnostic figure and print the quality summary.
    """
    figures_dir = Path(figures_dir)
    n_comp, n_samp = ic_signals.shape
    n_ch    = mixing.shape[0]
    nperseg  = int(welch_window_s  * fs)
    noverlap = int(welch_overlap_s * fs)
    ch_idx   = np.arange(n_ch)

    fig = plt.figure(figsize=(22, 24))
    gs  = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.32)
    ax_w  = fig.add_subplot(gs[0, 0])   # A weights
    ax_p  = fig.add_subplot(gs[0, 1])   # B PSD
    ax_t  = fig.add_subplot(gs[1, :])   # C trace
    ax_bp = fig.add_subplot(gs[2, 0])   # D back-projection
    ax_sc = fig.add_subplot(gs[2, 1])   # E scatter

    # ---- A: Weight distributions ----------------------------------------
    # Osanai: IC-EMG weight vector should be flat (uniform across channels + shanks)
    for k in range(n_comp):
        w = _normalize_weights(mixing[:, k])
        is_emg = (k == emg_idx)
        ax_w.plot(ch_idx, w,
                  color="#e74c3c" if is_emg else "#aaaaaa",
                  lw=1.8 if is_emg else 0.5,
                  alpha=1.0 if is_emg else 0.35,
                  label=f"IC-EMG (IC {emg_idx})" if is_emg else None,
                  zorder=10 if is_emg else 1)

    # Shade shank boundaries for the cross-shank uniformity check
    if positions is not None and len(shank_labels) == n_ch:
        _shade_shank_boundaries(ax_w, shank_labels)

    ax_w.axhline(0, color="black", lw=0.5, ls="--")
    ax_w.set_xlabel("Channel index")
    ax_w.set_ylabel("Normalised weight")
    ax_w.set_title("A — IC weight distributions\n"
                   "IC-EMG (red) should be flat and uniform across all channels")
    ax_w.legend(fontsize=8, loc="upper right")

    # ---- B: PSD of all ICs ----------------------------------------------
    # Osanai: IC-EMG must peak in 100–200 Hz band
    for k in range(n_comp):
        freqs, pxx = welch(ic_signals[k], fs=fs, nperseg=nperseg, noverlap=noverlap)
        pxx_db     = 10 * np.log10(pxx + 1e-30)
        is_emg     = (k == emg_idx)
        ax_p.plot(freqs, pxx_db,
                  color="#e74c3c" if is_emg else "#aaaaaa",
                  lw=1.8 if is_emg else 0.5,
                  alpha=1.0 if is_emg else 0.35,
                  label=f"IC-EMG (IC {emg_idx})" if is_emg else None,
                  zorder=10 if is_emg else 1)

    ax_p.axvspan(100, 200, color="#f39c12", alpha=0.15, label="100–200 Hz EMG band")
    ax_p.set_xlim(0, 200)
    ax_p.set_xlabel("Frequency (Hz)")
    ax_p.set_ylabel("PSD (dB/Hz)")
    ax_p.set_title("B — PSD of all ICs (0–200 Hz)\nIC-EMG (red): check for elevated power in EMG band")
    ax_p.legend(fontsize=8, loc="upper right")

    # ---- C: Raw IC-EMG trace + RMS envelope -----------------------------
    n_trace  = min(int(60 * fs), n_samp)
    t_trace  = np.arange(n_trace) / fs
    n_env    = min(int(60 * envelope_fs), len(envelope))
    t_env    = np.arange(n_env) / envelope_fs

    ax_t.plot(t_trace, ic_signals[emg_idx, :n_trace],
              color="#555555", lw=0.5, alpha=0.7, label="IC-EMG raw signal")
    ax2 = ax_t.twinx()
    ax2.plot(t_env, envelope[:n_env],
             color="#e74c3c", lw=1.5, label="RMS envelope (z-scored)")
    ax2.set_ylabel("RMS envelope (z-score)", color="#e74c3c")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("IC amplitude (a.u.)")
    ax_t.set_title(f"C — IC-EMG (IC {emg_idx}): raw signal + RMS envelope  [first 60 s]")
    lines  = ax_t.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax_t.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="upper right")

    # ---- D: Back-projection (spatial map + cleaned LFP) ----------------
    # Osanai §Methods: "back-projected IC-EMG amplitude uniform across all shanks"
    # back_proj_var[ch] = variance of (a_k × s_k) at channel ch
    a_k = mixing[:, emg_idx]
    back_proj_var = (np.outer(a_k, ic_signals[emg_idx])).var(axis=1)

    if positions is not None and len(positions) == n_ch:
        sc = ax_bp.scatter(
            positions[:, 0], positions[:, 1],
            c=back_proj_var, cmap="hot", s=50, edgecolors="none",
        )
        plt.colorbar(sc, ax=ax_bp, label="Back-proj variance")
        ax_bp.set_xlabel("x (µm)")
        ax_bp.set_ylabel("y (µm)")
    else:
        ax_bp.bar(ch_idx, back_proj_var, color="#e74c3c", width=0.8)
        ax_bp.set_xlabel("Channel index")
        ax_bp.set_ylabel("Back-proj variance")

    ax_bp.set_title("D — IC-EMG back-projection across channels\n"
                    "Colour = variance; should be uniform across all channels")

    # Inset: one raw channel vs cleaned (IC-EMG removed) for first 5 s
    ref_ch   = n_ch // 2
    n_inset  = min(5 * fs, n_samp)
    t_inset  = np.arange(n_inset) / fs
    cleaned  = data_clean[ref_ch, :n_inset] - np.outer(a_k, ic_signals[emg_idx])[ref_ch, :n_inset]
    axins    = ax_bp.inset_axes([0.05, -0.45, 0.9, 0.35])
    axins.plot(t_inset, data_clean[ref_ch, :n_inset], color="#888888", lw=0.5,
               alpha=0.7, label="Raw LFP")
    axins.plot(t_inset, cleaned, color="#2980b9", lw=0.7,
               label="Cleaned (IC-EMG removed)")
    axins.set_xlabel("Time (s)")
    axins.set_title(f"Channel {ref_ch}: raw vs IC-EMG removed", fontsize=8)
    axins.legend(fontsize=7)

    # ---- E: Scatter (weight mean, weight SD) coloured by amplitude ratio ---
    wm  = np.array([s.weight_mean     for s in ic_stats])
    wsd = np.array([s.weight_sd       for s in ic_stats])
    ar  = np.array([s.amplitude_ratio for s in ic_stats])

    sc2 = ax_sc.scatter(wm, wsd, c=ar, cmap="viridis", s=60,
                        edgecolors="black", linewidths=0.4)
    ax_sc.scatter(wm[emg_idx], wsd[emg_idx],
                  c="red", s=180, marker="*", zorder=5,
                  label=f"IC-EMG (IC {emg_idx})")
    ax_sc.axhline(weight_sd_threshold, color="red", lw=1.2, ls="--",
                  label=f"SD threshold = {weight_sd_threshold}")
    plt.colorbar(sc2, ax=ax_sc, label="Amplitude ratio")
    ax_sc.set_xlabel("Weight mean")
    ax_sc.set_ylabel("Weight SD")
    ax_sc.set_title("E — IC scatter: (weight mean, weight SD)\n"
                    "colour = amplitude ratio;  IC-EMG = red star")
    ax_sc.legend(fontsize=8)

    fig.suptitle(
        "IC-EMG Pipeline — Diagnostic Report\nOsanai et al. 2023, Stage 1 (Cell Reports Methods)",
        fontsize=13, y=1.002,
    )
    out = figures_dir / "step7_diagnostics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Step 7] Diagnostic figure → {out}")

    # ---- Printed quality summary ----------------------------------------
    n_uniform = sum(1 for s in ic_stats if s.weight_sd < weight_sd_threshold)
    es        = ic_stats[emg_idx]
    print("\n" + "=" * 62)
    print("  QUALITY SUMMARY — Osanai et al. 2023 Stage 1")
    print("=" * 62)
    print(f"  IC-EMG component       : IC {emg_idx}")
    print(f"  Weight SD              : {es.weight_sd:.4f}  "
          f"(target < {weight_sd_threshold}  "
          f"{'PASS' if es.weight_sd < weight_sd_threshold else 'FAIL'})")
    print(f"  EMG-band peak          : {es.emg_band_peak_hz:.1f} Hz  "
          f"({'PASS — local peak above 100 Hz floor' if es.psd_peak_in_emg_band else 'FAIL — peak at 100 Hz floor (pure 1/f, no EMG bump)'})")
    print(f"  Amplitude ratio        : {es.amplitude_ratio:.3f}")
    print(f"  Uniform ICs (SD<{weight_sd_threshold})  : {n_uniform}  "
          f"({'OK' if n_uniform == 1 else '*** FAIL — revisit Steps 2-3 (Osanai) ***'})")
    print("=" * 62 + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_weights(w: np.ndarray) -> np.ndarray:
    """max|w| = 1, flip so mean > 0  (Osanai normalisation)."""
    w = w.copy()
    m = np.max(np.abs(w))
    if m > 0:
        w /= m
    if w.mean() < 0:
        w = -w
    return w


def _shade_shank_boundaries(ax, shank_labels: np.ndarray):
    """Shade alternating shanks with light grey bands for visual separation."""
    unique_shanks = np.unique(shank_labels)
    palette       = ["#f0f0f0", "#e0e8f0"]
    for i, sh in enumerate(unique_shanks):
        idx  = np.where(shank_labels == sh)[0]
        if len(idx) == 0:
            continue
        lo, hi = idx[0] - 0.5, idx[-1] + 0.5
        ax.axvspan(lo, hi, alpha=0.4, color=palette[i % 2], zorder=0,
                   label=f"Shank {sh}" if i < 4 else None)
