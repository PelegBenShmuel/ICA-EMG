"""
Step 3 — Bad-Channel Detection & Removal
(Osanai §Methods: "bad channel rejection — the most critical preprocessing step")

Osanai stresses this harder than anything else: residual bad channels produce spurious
uniform-weight ICs that are indistinguishable from IC-EMG by the weight-SD criterion
alone, causing false positives. If Step 5 reports more than one IC with weight SD < 0.1,
the first thing to revisit is this step.

Three criteria (standard; Osanai does not publish exact thresholds):
  1. Nonfunctional   — mean cross-correlation with spatial neighbours < 0.4
                       (dead electrode, disconnected, or shorted to ground)
  2. Degraded        — RMS > median + 5×MAD  (high-amplitude broadband noise)
  3. Line-noise dominated — power in 49–51 Hz / broadband 1–499 Hz power > 0.4
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch

# ---- thresholds (Osanai §Methods does not specify exact values) ----
XCORR_THRESH     = 0.4   # below → nonfunctional
RMS_MAD_FACTOR   = 5.0   # above → degraded
LINENOISE_RATIO  = 0.4   # above → line-noise dominated


def detect_and_remove_bad_channels(
    data: np.ndarray,
    channel_ids: list,
    fs: int,
    figures_dir: Path = None,
    xcorr_thresh: float    = XCORR_THRESH,
    rms_mad_factor: float  = RMS_MAD_FACTOR,
    linenoise_ratio: float = LINENOISE_RATIO,
) -> tuple:
    """
    Flag and remove bad channels; produce a confirmation figure.

    Osanai §Methods: "Channels with low cross-correlation to neighbours (< 0.4),
    abnormally high variance, or strong line-noise contamination were excluded
    prior to ICA and confirmed by visual inspection."

    Returns
    -------
    data_clean  : (n_good, n_samples) µV
    good_ids    : list[str]
    bad_ids     : list[str]
    bad_details : list[dict]  — per-bad-channel metrics for reporting
                  keys: id, xcorr, rms, line_ratio, reasons
    """
    n_ch = data.shape[0]
    bad_flags = np.zeros(n_ch, dtype=bool)

    # 1. Nonfunctional: mean Pearson r with ±2 nearest-index neighbours < threshold
    #    (Osanai: "cross-correlation with adjacent electrodes")
    xcorr = _neighbour_xcorr(data)
    flag_xcorr = xcorr < xcorr_thresh
    bad_flags |= flag_xcorr
    print(f"[Step 3] Nonfunctional (xcorr < {xcorr_thresh}): {flag_xcorr.sum()} channels")

    # 2. Degraded: RMS outlier — more than rms_mad_factor × MAD above median
    rms        = np.sqrt(np.mean(data ** 2, axis=1))
    med_rms    = np.median(rms)
    mad_rms    = np.median(np.abs(rms - med_rms))
    rms_thresh = med_rms + rms_mad_factor * mad_rms
    flag_rms   = rms > rms_thresh
    bad_flags |= flag_rms
    print(f"[Step 3] Degraded (RMS > {rms_mad_factor}×MAD above median = {rms_thresh:.1f} µV): "
          f"{flag_rms.sum()} channels")

    # 3. Line-noise dominated: 50 Hz band / broadband > threshold
    line_ratios = _linenoise_ratios(data, fs)
    flag_line   = line_ratios > linenoise_ratio
    bad_flags  |= flag_line
    print(f"[Step 3] Line-noise (50 Hz ratio > {linenoise_ratio}): {flag_line.sum()} channels")

    good_idx   = np.where(~bad_flags)[0]
    bad_idx    = np.where(bad_flags)[0]
    data_clean = data[good_idx]
    good_ids   = [channel_ids[i] for i in good_idx]
    bad_ids    = [channel_ids[i] for i in bad_idx]

    # Build per-channel detail records for reporting
    bad_details = []
    for i in bad_idx:
        reasons = []
        if flag_xcorr[i]:
            reasons.append(f"xcorr={xcorr[i]:.3f} < {xcorr_thresh}")
        if flag_rms[i]:
            reasons.append(f"RMS={rms[i]:.1f} µV > {rms_thresh:.1f}")
        if flag_line[i]:
            reasons.append(f"line_ratio={line_ratios[i]:.3f} > {linenoise_ratio}")
        bad_details.append(dict(
            id         = channel_ids[i],
            xcorr      = float(xcorr[i]),
            rms        = float(rms[i]),
            line_ratio = float(line_ratios[i]),
            reasons    = reasons,
        ))

    # Print detailed table
    print(f"\n[Step 3] Bad channels ({len(bad_idx)} flagged / {n_ch} total):")
    if bad_details:
        col_w = max(len(d['id']) for d in bad_details) + 2
        print(f"  {'Channel':<{col_w}}  {'xcorr':>6}  {'RMS(µV)':>8}  {'LineRatio':>9}  Reason(s)")
        print("  " + "-" * (col_w + 35))
        for d in bad_details:
            print(f"  {d['id']:<{col_w}}  {d['xcorr']:>6.3f}  {d['rms']:>8.1f}  "
                  f"{d['line_ratio']:>9.3f}  {'; '.join(d['reasons'])}")
    print(f"[Step 3] {len(good_idx)} channels remain after removal.\n")

    if figures_dir is not None:
        _plot_channel_overview(data, bad_flags, rms, xcorr, channel_ids, fs, figures_dir)

    return data_clean, good_ids, bad_ids, bad_details


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _neighbour_xcorr(data: np.ndarray, n_neighbors: int = 2) -> np.ndarray:
    """Mean Pearson r with the ±n_neighbors nearest channels (by index)."""
    n_ch  = data.shape[0]
    # z-normalise each channel once (avoids recomputing per pair)
    demeaned = data - data.mean(axis=1, keepdims=True)
    norms    = np.linalg.norm(demeaned, axis=1)
    norms[norms == 0] = 1.0
    z = demeaned / norms[:, None]     # (n_ch, n_samples), unit-norm rows

    scores = np.zeros(n_ch)
    for i in range(n_ch):
        nbrs = [j for j in range(max(0, i - n_neighbors),
                                  min(n_ch, i + n_neighbors + 1)) if j != i]
        if nbrs:
            scores[i] = np.array([float(z[i] @ z[j]) for j in nbrs]).mean()
    return scores


def _linenoise_ratios(data: np.ndarray, fs: int) -> np.ndarray:
    """Return 49–51 Hz / broadband PSD ratio for every channel."""
    ratios = np.zeros(data.shape[0])
    for i, ch in enumerate(data):
        freqs, pxx = welch(ch, fs=fs, nperseg=min(4 * fs, len(ch)))
        line_mask  = (freqs >= 49) & (freqs <= 51)
        broad_mask = (freqs >= 1)  & (freqs <= 499)
        if broad_mask.sum() == 0:
            continue
        ratios[i] = pxx[line_mask].sum() / (pxx[broad_mask].sum() + 1e-30)
    return ratios


def _plot_channel_overview(data, bad_flags, rms, xcorr, channel_ids, fs, figures_dir: Path):
    """
    Three-panel figure: stacked traces (first 10 s) + RMS bars + xcorr bars.
    Bad channels shown in red.  Osanai: "confirmed by visual inspection".
    """
    n_ch   = data.shape[0]
    n_disp = min(data.shape[1], fs * 10)
    t      = np.arange(n_disp) / fs
    colors = ["#e74c3c" if b else "#555555" for b in bad_flags]

    fig, axes = plt.subplots(1, 3, figsize=(20, max(6, n_ch * 0.2)))
    ax_tr, ax_rms, ax_xc = axes

    # Stacked traces
    spacing = float(np.percentile(np.abs(data[:, :n_disp]), 95)) * 3 + 1e-9
    for i in range(n_ch):
        ax_tr.plot(t, data[i, :n_disp] + i * spacing,
                   lw=0.4, color=colors[i], alpha=0.85)
    ax_tr.set_xlabel("Time (s)")
    ax_tr.set_yticks(np.arange(n_ch) * spacing)
    ax_tr.set_yticklabels(channel_ids, fontsize=4)
    ax_tr.set_title("All subsampled channels\n(red = flagged bad)")

    # RMS
    ax_rms.barh(np.arange(n_ch), rms, color=colors)
    ax_rms.set_xlabel("RMS (µV)")
    ax_rms.set_yticks(np.arange(n_ch))
    ax_rms.set_yticklabels(channel_ids, fontsize=4)
    ax_rms.set_title("Channel RMS")

    # Cross-correlation
    ax_xc.barh(np.arange(n_ch), xcorr, color=colors)
    ax_xc.axvline(XCORR_THRESH, color="red", lw=1.2, ls="--",
                  label=f"threshold = {XCORR_THRESH}")
    ax_xc.set_xlabel("Mean neighbour xcorr")
    ax_xc.set_yticks(np.arange(n_ch))
    ax_xc.set_yticklabels(channel_ids, fontsize=4)
    ax_xc.set_title("Neighbour cross-correlation")
    ax_xc.legend(fontsize=8)

    fig.suptitle("Step 3 — Bad Channel Detection (Osanai: most critical step)", fontsize=11)
    fig.tight_layout()
    out = Path(figures_dir) / "step3_bad_channels.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[Step 3] Bad-channel figure → {out}")
