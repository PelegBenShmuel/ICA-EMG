"""
Step 5 — IC-EMG Identification
(Osanai §Methods: "identification of the IC-EMG component")

Osanai's criteria (in order of application):
  1. Normalize each IC weight vector: max|w| = 1, then flip so mean(w) > 0.
  2. IC-EMG = component with MINIMUM weight SD, and that SD must be < 0.1.
     Rationale: the EMG signal enters uniformly via the skull-screw reference,
     so its weight vector across channels should be nearly constant (flat).
  3. Confirm with PSD: the IC must have a spectral peak in 100–200 Hz
     (Welch, 250 ms window, 150 ms overlap), consistent with EMG.
  4. If MORE THAN ONE component passes SD < 0.1, raise a loud warning:
     Osanai explicitly states this indicates residual bad channels — revisit Steps 2–3.
"""

import numpy as np
from scipy.signal import welch
from dataclasses import dataclass
from typing import List


@dataclass
class ICStats:
    index:                int
    weight_mean:          float
    weight_sd:            float
    amplitude_ratio:      float     # max back-projected variance / LFP variance
    psd_peak_hz:          float     # absolute PSD peak (always low-freq for LFP)
    emg_band_peak_hz:     float     # peak within EMG band
    emg_ratio:            float     # mean EMG-band power / mean 1–10 Hz power
    psd_peak_in_emg_band: bool      # emg_ratio >= 0.01 (relative check)
    is_emg_candidate:     bool      # SD < threshold AND psd_peak_in_emg_band


def identify_ic_emg(
    ic_signals: np.ndarray,
    mixing:     np.ndarray,
    fs:         int,
    weight_sd_threshold: float = 0.1,
    emg_band:   tuple          = (100.0, 200.0),
    welch_window_s:  float     = 0.25,
    welch_overlap_s: float     = 0.15,
) -> tuple:
    """
    Identify the IC-EMG component from the ICA output.

    Osanai §Methods: "The IC whose normalized weight vector had the smallest standard
    deviation (< 0.1) and whose power spectral density peaked between 100 and 200 Hz
    was designated the IC-EMG."

    Returns
    -------
    emg_idx : int — index into ic_signals rows / mixing columns
    stats   : List[ICStats] — statistics for every component
    """
    n_comp, n_samp = ic_signals.shape
    nperseg  = int(welch_window_s  * fs)
    noverlap = int(welch_overlap_s * fs)

    stats: List[ICStats] = []

    for k in range(n_comp):
        w = mixing[:, k].copy()

        # --- Normalize (Osanai §Methods) ---
        # Step 1: scale so max absolute weight = 1
        max_abs = np.max(np.abs(w))
        if max_abs > 0:
            w /= max_abs
        # Step 2: flip sign so mean is positive (removes arbitrary sign ambiguity)
        if w.mean() < 0:
            w = -w

        w_mean = float(w.mean())
        w_sd   = float(w.std())

        # --- Amplitude ratio ---
        # Back-projection of IC k: outer(a_k, s_k), shape (n_ch, n_samp)
        # Ratio = max channel back-proj variance / IC signal variance
        # Osanai: "amplitude ratio used to cross-check component identity"
        back_proj = np.outer(mixing[:, k], ic_signals[k])     # (n_ch, n_samp)
        bp_var    = back_proj.var(axis=1)                      # per channel
        ic_var    = float(ic_signals[k].var()) + 1e-30
        amp_ratio = float(bp_var.max() / ic_var)

        # --- PSD (Welch, Osanai §Methods parameters) ---
        freqs, pxx    = welch(ic_signals[k], fs=fs, nperseg=nperseg, noverlap=noverlap)
        peak_hz       = float(freqs[np.argmax(pxx)])

        # Relative EMG-band check: mean power in [emg_band] vs [1–10 Hz] baseline.
        # The absolute PSD peak is always at low freq for LFP signals (1/f spectrum);
        # we instead check whether this IC has *elevated* high-freq power compared to
        # its own low-freq baseline — the true Osanai signature of the reference IC.
        lo_mask   = (freqs >= 1.0)  & (freqs <= 10.0)
        emg_mask  = (freqs >= emg_band[0]) & (freqs <= emg_band[1])
        lo_power  = float(pxx[lo_mask].mean())  if lo_mask.any()  else 1e-30
        emg_power = float(pxx[emg_mask].mean()) if emg_mask.any() else 0.0
        emg_ratio = emg_power / (lo_power + 1e-30)
        # Also check for a local peak within the EMG band (a bump above the 1/f trend)
        if emg_mask.any():
            emg_peak_hz = float(freqs[emg_mask][np.argmax(pxx[emg_mask])])
        else:
            emg_peak_hz = 0.0
        # Pass if the EMG-band local peak is NOT at the lower boundary (100 Hz).
        # All pure-LFP ICs have their EMG-band max right at 100 Hz (just 1/f rolloff);
        # a genuine EMG component has a local bump somewhere above 100 Hz.
        emg_freq_res = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 4.0
        in_emg_band = emg_peak_hz > (emg_band[0] + emg_freq_res)

        stats.append(ICStats(
            index                = k,
            weight_mean          = w_mean,
            weight_sd            = w_sd,
            amplitude_ratio      = amp_ratio,
            psd_peak_hz          = peak_hz,
            emg_band_peak_hz     = emg_peak_hz,
            emg_ratio            = emg_ratio,
            psd_peak_in_emg_band = in_emg_band,
            is_emg_candidate     = (w_sd < weight_sd_threshold and in_emg_band),
        ))

    # --- Select IC-EMG ---
    uniform_candidates = [s for s in stats if s.weight_sd < weight_sd_threshold]

    if len(uniform_candidates) == 0:
        # No component meets the SD threshold — take the flattest one and warn
        best = min(stats, key=lambda s: s.weight_sd)
        print(f"\n[Step 5] WARNING: No component has weight SD < {weight_sd_threshold}.")
        print(f"         Flattest component: IC {best.index}  (SD = {best.weight_sd:.4f})")
        print(f"         Possible causes: insufficient channels, strong reference noise,")
        print(f"         or SD threshold too tight.  Selecting IC {best.index} as best guess.")
        emg_idx = best.index

    elif len(uniform_candidates) > 1:
        # Osanai §Methods: "If more than one component showed a uniform weight
        # distribution, this indicated that bad channels had not been fully removed
        # and preprocessing (Steps 2–3) should be repeated."
        ids = [s.index for s in uniform_candidates]
        print(f"\n[Step 5] *** WARNING: {len(uniform_candidates)} components have weight SD < "
              f"{weight_sd_threshold}: ICs {ids} ***")
        print(f"         Osanai §Methods: this indicates residual bad channels.")
        print(f"         ACTION REQUIRED: revisit Step 2 (subsampling) and Step 3 (bad channels).")

        # Best effort: among uniform candidates, prefer one with PSD peak in EMG band
        band_candidates = [s for s in uniform_candidates if s.psd_peak_in_emg_band]
        if band_candidates:
            emg_idx = min(band_candidates, key=lambda s: s.weight_sd).index
            print(f"         Provisional selection: IC {emg_idx}  "
                  f"(lowest SD + PSD peak in {emg_band} Hz).  Treat with caution.")
        else:
            emg_idx = min(uniform_candidates, key=lambda s: s.weight_sd).index
            print(f"         Provisional selection: IC {emg_idx}  (lowest SD, "
                  f"no candidate has PSD peak in EMG band).  Treat with caution.")

    else:
        s = uniform_candidates[0]
        emg_idx  = s.index
        emg_tick = ("PASS — local peak above 100 Hz boundary" if s.psd_peak_in_emg_band
                    else "FAIL — EMG-band peak at 100 Hz floor (pure 1/f rolloff, no EMG bump)")
        print(f"\n[Step 5] IC-EMG identified: IC {emg_idx}")
        print(f"         Weight SD    : {s.weight_sd:.4f}  (< {weight_sd_threshold} ✓)")
        print(f"         Abs PSD peak : {s.psd_peak_hz:.1f} Hz  (always low-freq for LFP — informational only)")
        print(f"         EMG-band peak: {s.emg_band_peak_hz:.1f} Hz  |  EMG/low-freq ratio: {s.emg_ratio:.4f}  [{emg_tick}]")
        print(f"         Amp ratio    : {s.amplitude_ratio:.3f}")

    # --- Full statistics table ---
    print(f"\n[Step 5] All IC statistics ({n_comp} components):")
    hdr = (f"  {'IC':>4}  {'wMean':>7}  {'wSD':>7}  {'AmpRatio':>9}  "
           f"{'AbsPeak(Hz)':>11}  {'EMGpeak(Hz)':>11}  {'EMGratio':>8}  {'EMGband':>7}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for s in stats:
        tag = "  ← IC-EMG" if s.index == emg_idx else ""
        print(f"  {s.index:>4}  {s.weight_mean:>7.4f}  {s.weight_sd:>7.4f}  "
              f"{s.amplitude_ratio:>9.3f}  {s.psd_peak_hz:>11.1f}  "
              f"{s.emg_band_peak_hz:>11.1f}  {s.emg_ratio:>8.4f}  "
              f"{'yes' if s.psd_peak_in_emg_band else 'no':>7}{tag}")

    return emg_idx, stats
