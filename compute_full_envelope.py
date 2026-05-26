"""
Compute IC-EMG RMS envelope for the full 23-hour LFP recording.

Steps:
  1. Fit Picard ICA on the first hour of data (same parameters as pipeline.py)
     to obtain the unmixing row for the IC-EMG component.
  2. Apply that unmixing row to the entire recording in 1-hour chunks
     (~1 GB/chunk, fits comfortably in RAM).
  3. For each chunk: bandpass 50-500 Hz → 100 ms RMS windows.
  4. Concatenate all chunks, z-score across the full recording, save.

Output files (in results/):
    IC_EMG_envelope_full.npy  — (n_windows,) float32, z-scored RMS @ 10 Hz
    IC_EMG_envelope_full_t.npy — (n_windows,) float32, time in seconds

Run:
    python compute_full_envelope.py
"""

import time
import numpy as np
from pathlib import Path
from math import gcd
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, resample_poly
from scipy.linalg import pinv
from picard import picard
import spikeinterface.extractors as se

from src.step2_geometry import get_retained_channel_ids
from src.step3_bad_channels import detect_and_remove_bad_channels
from src.step5_identify import identify_ic_emg

# ── per-rat configuration — add a new entry here for each rat ──────────────
RAT_ROOT = Path(r"D:\Peleg")

RAT_DB = {
    "MS18": {
        "bin":  RAT_ROOT / "MS18" / "MS18_Ext2End_v3_g0_t0.imec0.lf.bin",
        "meta": RAT_ROOT / "MS18" / "MS18_Ext2End_v3_g0_t0.imec0.lf.meta",
    },
    # "MS19": {
    #     "bin":  RAT_ROOT / "MS19" / "MS19_....lf.bin",
    #     "meta": RAT_ROOT / "MS19" / "MS19_....lf.meta",
    # },
}

rat = "MS18"   # <-- change this to switch rats

BIN_PATH    = str(RAT_DB[rat]["bin"])
META_PATH   = str(RAT_DB[rat]["meta"])
RESULTS_DIR = RAT_ROOT / rat / "IC-EMG"

# ── parameters (must match pipeline.py) ────────────────────────────────────
TARGET_FS          = 2000      # Hz
SPACING_UM         = 240.0     # µm
ICA_FIT_S          = 3600.0   # fit ICA on first hour
ICA_DS_FACTOR      = 10        # downsample factor for ICA fitting
BP_LOW, BP_HIGH    = 50.0, 500.0   # Hz — envelope bandpass
RMS_WIN_S          = 0.1       # s — 100 ms windows (Osanai)
CHUNK_S            = 3600.0   # s — 1 hour per chunk
LINE_FREQ          = 50.0      # Hz
HOURS_TO_ANALYZE   = None      # set to an integer to limit hours processed
# ──────────────────────────────────────────────────────────────────────────


def preprocess(raw_uv: np.ndarray, native_fs: float) -> np.ndarray:
    """Bandpass 0.1–500 Hz → resample → notch 50 Hz harmonics."""
    sos    = butter(4, [0.1, 500.0], btype="bandpass", fs=native_fs, output="sos")
    data   = sosfiltfilt(sos, raw_uv, axis=1).astype(np.float32)

    g    = gcd(int(round(native_fs)), TARGET_FS)
    data = resample_poly(data, TARGET_FS // g, int(round(native_fs)) // g,
                         axis=1).astype(np.float32)

    harmonics = [LINE_FREQ * k for k in range(1, int(BP_HIGH / LINE_FREQ) + 1)
                 if LINE_FREQ * k < BP_HIGH]
    for f0 in harmonics:
        b, a = iirnotch(f0, Q=30, fs=TARGET_FS)
        data = filtfilt(b, a, data, axis=1).astype(np.float32)

    return data


def rms_envelope(ic_emg: np.ndarray) -> np.ndarray:
    """50–500 Hz bandpass → 100 ms RMS windows. Returns raw RMS (no z-score)."""
    sos      = butter(4, [BP_LOW, BP_HIGH], btype="bandpass", fs=TARGET_FS, output="sos")
    filtered = sosfiltfilt(sos, ic_emg)
    win_samp = int(RMS_WIN_S * TARGET_FS)
    n_win    = len(filtered) // win_samp
    trimmed  = filtered[:n_win * win_samp].reshape(n_win, win_samp)
    return np.sqrt(np.mean(trimmed ** 2, axis=1)).astype(np.float32)


def fit_ica(retained_ids, recording, native_fs):
    """Load first ICA_FIT_S seconds, preprocess, run Picard, return unmixing row."""
    print(f"\n[ICA] Loading first {ICA_FIT_S/3600:.1f} h for ICA fitting …")
    end_frame = min(int(ICA_FIT_S * native_fs), recording.get_num_samples())
    raw_uv = recording.get_traces(
        start_frame=0, end_frame=end_frame,
        channel_ids=retained_ids, return_scaled=True,
    ).T.astype(np.float32)

    data = preprocess(raw_uv, native_fs)
    del raw_uv

    # Bad channel removal (no figure saved)
    print("[ICA] Detecting bad channels …")
    data_clean, good_ids, bad_ids, _ = detect_and_remove_bad_channels(
        data, retained_ids, TARGET_FS, figures_dir=None,
    )
    del data

    # Downsample for ICA fitting
    data_fit = data_clean[:, ::ICA_DS_FACTOR]
    n_ch     = data_clean.shape[0]
    print(f"[ICA] Fitting Picard on {data_fit.shape[1]} samples @ "
          f"{TARGET_FS/ICA_DS_FACTOR:.0f} Hz, {n_ch} channels …")

    K, W, _ = picard(data_fit, ortho=True, extended=True, centering=True,
                     max_iter=500, tol=1e-5, random_state=42, verbose=False)
    W_full = (W @ K).astype(np.float32)   # (n_ch, n_ch) unmixing matrix
    mixing = pinv(W_full).astype(np.float32)

    # Identify IC-EMG on the fit data
    ic_signals = (W_full @ data_clean).astype(np.float32)
    emg_idx, _ = identify_ic_emg(ic_signals, mixing, TARGET_FS)
    del data_clean, ic_signals

    unmixing_row = W_full[emg_idx]    # (n_ch,) — apply this to new chunks
    print(f"[ICA] IC-EMG = IC {emg_idx}  |  unmixing row shape: {unmixing_row.shape}")

    # Save for reference
    np.save(RESULTS_DIR / "IC_EMG_unmixing_row.npy", unmixing_row)

    return unmixing_row, good_ids, emg_idx, mixing


def main():
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── geometry ──────────────────────────────────────────────────────────
    retained_ids, _, _ = get_retained_channel_ids(
        BIN_PATH, META_PATH, target_spacing_um=SPACING_UM,
    )

    folder    = Path(BIN_PATH).parent
    recording = se.read_spikeglx(folder, stream_name="imec0.lf", load_sync_channel=False)
    native_fs = recording.get_sampling_frequency()
    total_s   = recording.get_num_samples() / native_fs
    print(f"\nRecording: {total_s/3600:.2f} h  @ {native_fs:.2f} Hz")

    if HOURS_TO_ANALYZE is not None:
        total_s = min(total_s, HOURS_TO_ANALYZE * 3600.0)
        print(f"[INFO] Limiting to {HOURS_TO_ANALYZE} h ({total_s:.0f} s)")

    # ── Step 1: fit ICA, get unmixing row ─────────────────────────────────
    unmixing_row, good_ids, emg_idx, mixing = fit_ica(retained_ids, recording, native_fs)

    # ── Step 2: apply to full recording in chunks ─────────────────────────
    t_starts    = np.arange(0, total_s, CHUNK_S)
    envelope_fs = 1.0 / RMS_WIN_S
    all_rms     = []
    psd_freqs   = None   # computed from first chunk for validation
    psd_pxx     = None

    print(f"\n[Envelope] Processing {len(t_starts)} chunks of "
          f"{CHUNK_S/3600:.1f} h …\n")

    for i, t_start in enumerate(t_starts):
        duration = min(CHUNK_S, total_s - t_start)
        print(f"  [{i+1:02d}/{len(t_starts):02d}]  "
              f"{t_start/3600:5.2f} h – {(t_start+duration)/3600:5.2f} h … ",
              end="", flush=True)
        ct = time.perf_counter()

        start_frame = int(t_start * native_fs)
        end_frame   = min(int((t_start + duration) * native_fs),
                          recording.get_num_samples())

        raw_uv = recording.get_traces(
            start_frame  = start_frame,
            end_frame    = end_frame,
            channel_ids  = good_ids,
            return_scaled= True,
        ).T.astype(np.float32)

        data   = preprocess(raw_uv, native_fs)
        del raw_uv

        ic_emg = (unmixing_row @ data).astype(np.float32)
        del data

        # Compute PSD from first chunk for validation figure
        if i == 0:
            from scipy.signal import welch as _welch
            psd_freqs, psd_pxx = _welch(ic_emg, fs=TARGET_FS,
                                         nperseg=int(2.0 * TARGET_FS),
                                         noverlap=int(1.0 * TARGET_FS))

        rms = rms_envelope(ic_emg)
        del ic_emg

        all_rms.append(rms)
        print(f"{len(rms):6d} windows  ({time.perf_counter()-ct:.0f} s)")

    # ── Step 3: concatenate and z-score across full recording ─────────────
    full_rms = np.concatenate(all_rms).astype(np.float32)
    mu, std  = float(full_rms.mean()), float(full_rms.std())
    envelope = ((full_rms - mu) / std).astype(np.float32) if std > 0 \
               else (full_rms - mu).astype(np.float32)

    t_vec = (np.arange(len(envelope), dtype=np.float32) / envelope_fs)

    out_env = RESULTS_DIR / "IC_EMG_envelope_full.npy"
    out_t   = RESULTS_DIR / "IC_EMG_envelope_full_t.npy"
    np.save(out_env, envelope)
    np.save(out_t,   t_vec)

    elapsed = time.perf_counter() - t_total
    print(f"\n{'='*60}")
    print(f"  Done.")
    print(f"  Total windows : {len(envelope):,}  ({len(envelope)/envelope_fs/3600:.2f} h @ {envelope_fs:.0f} Hz)")
    print(f"  z-score       : mean={envelope.mean():.3f}, std={envelope.std():.3f}")
    print(f"  Saved         : {out_env}")
    print(f"  Saved         : {out_t}")
    print(f"  Total elapsed : {elapsed/60:.1f} min")
    print(f"{'='*60}")

    # ── Validation figures ─────────────────────────────────────────────────
    print("\n>>> Generating validation figures ...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: IC-EMG envelope over time
    t_hours = t_vec / 3600.0
    fig, ax = plt.subplots(figsize=(14, 4), facecolor="white")
    ax.set_facecolor("white")
    ax.plot(t_hours, envelope, color="#2166ac", lw=0.6, alpha=0.85)
    ax.set_xlabel("Time (h)", fontsize=13)
    ax.set_ylabel("IC-EMG (z-score)", fontsize=13)
    ax.set_title(f"IC-EMG Envelope - {rat}  ({len(envelope)/envelope_fs/3600:.2f} h @ {envelope_fs:.0f} Hz)",
                 fontsize=14, pad=4)
    ax.set_xlim(t_hours[0], t_hours[-1])
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    fig.tight_layout()
    out_fig1 = fig_dir / "IC_EMG_envelope.png"
    fig.savefig(out_fig1, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_fig1}")

    # Figure 2: IC weight mean & SD — IC-EMG vs all other ICs (Osanai Fig 2Eb style)
    def _normalise(w):
        w = w.copy()
        mx = np.max(np.abs(w))
        if mx > 0:
            w /= mx
        if w.mean() < 0:
            w = -w
        return w

    n_ics = mixing.shape[1]
    w_means = np.array([_normalise(mixing[:, i]).mean() for i in range(n_ics)], dtype=np.float32)
    w_sds   = np.array([_normalise(mixing[:, i]).std()  for i in range(n_ics)], dtype=np.float32)

    emg_wmean    = float(w_means[emg_idx])
    emg_wsd      = float(w_sds[emg_idx])
    other_wmeans = np.delete(w_means, emg_idx)
    other_wsds   = np.delete(w_sds,   emg_idx)

    from scipy import stats as _stats
    t_mean, p_mean = _stats.ttest_1samp(other_wmeans, popmean=emg_wmean)
    t_sd,   p_sd   = _stats.ttest_1samp(other_wsds,   popmean=emg_wsd)

    def _sig(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "n.s."

    print(f"  Weight mean: IC-EMG={emg_wmean:.3f}  others={other_wmeans.mean():.3f}  "
          f"p={p_mean:.2e} {_sig(p_mean)}")
    print(f"  Weight SD:   IC-EMG={emg_wsd:.4f}  others={other_wsds.mean():.4f}  "
          f"p={p_sd:.2e} {_sig(p_sd)}")

    EMG_COL, OTHER_COL = "#2166ac", "#aaaaaa"
    BAR_W = 0.55
    RNG   = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(5, 3.5), facecolor="white")
    fig.subplots_adjust(wspace=0.55)

    panels = [
        (axes[0], emg_wmean, other_wmeans, "Weight mean", t_mean, p_mean, len(other_wmeans)-1),
        (axes[1], emg_wsd,   other_wsds,   "Weight SD",   t_sd,   p_sd,   len(other_wsds)-1),
    ]
    for ax, uni_val, other_vals, ylabel, t_stat, p_val, dof in panels:
        ax.set_facecolor("white")
        other_mean = other_vals.mean()
        other_sem  = other_vals.std(ddof=1) / np.sqrt(len(other_vals))
        ax.bar(0, uni_val,    width=BAR_W, color=EMG_COL,   alpha=0.85, zorder=2)
        ax.bar(1, other_mean, width=BAR_W, color=OTHER_COL, alpha=0.85, zorder=2,
               yerr=other_sem,
               error_kw=dict(elinewidth=0.8, capsize=4, capthick=0.8, ecolor="black"))
        ax.scatter(0, uni_val, color="white", edgecolors=EMG_COL, s=22, zorder=4, linewidths=0.8)
        jitter = RNG.uniform(-0.12, 0.12, len(other_vals))
        ax.scatter(1 + jitter, other_vals, color="#444444", s=6, alpha=0.6, zorder=4, linewidths=0)
        y_max  = max(uni_val, other_mean + other_sem)
        y_top  = y_max * 1.22
        y_line = y_max * 1.12
        ax.plot([0, 0, 1, 1], [y_line * 0.97, y_top, y_top, y_line * 0.97], lw=0.8, color="black")
        ax.text(0.5, y_top * 1.01, _sig(p_val), ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["IC-EMG", "others"], fontsize=8, rotation=15, ha="right")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, y_top * 1.18)
        ax.tick_params(labelsize=8, length=3, width=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"IC Weight Distribution - {rat}  (IC {emg_idx})", fontsize=10, y=1.02)
    out_fig2 = fig_dir / "IC_EMG_weight_stats.png"
    fig.savefig(out_fig2, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_fig2}")

    # Figure 3: IC-EMG PSD (0–500 Hz, from first chunk)
    if psd_freqs is not None:
        mask   = psd_freqs <= 200
        freqs  = psd_freqs[mask]
        pxx_db = 10 * np.log10(psd_pxx[mask] + 1e-30)

        fig, ax = plt.subplots(figsize=(9, 4), facecolor="white")
        ax.set_facecolor("white")
        ax.plot(freqs, pxx_db, color="#2166ac", lw=1.2)
        ax.fill_between(freqs, pxx_db.min() - 2, pxx_db, color="#2166ac", alpha=0.10)
        ax.axvspan(100, 200, color="#f0a500", alpha=0.12, label="EMG band (100-200 Hz)")

        # mark peak within EMG band
        emg_mask = (freqs >= 100) & (freqs <= 200)
        if emg_mask.any():
            peak_f = freqs[emg_mask][np.argmax(psd_pxx[mask][emg_mask])]
            peak_p = pxx_db[emg_mask].max()
            ax.axvline(peak_f, color="#f0a500", lw=1.0, ls="--", alpha=0.9)
            ax.text(peak_f + 2, peak_p + 0.3, f"{peak_f:.0f} Hz",
                    color="#b07000", fontsize=9, va="bottom")

        ax.set_xlim(0, 200)
        ax.set_xlabel("Frequency (Hz)", fontsize=13)
        ax.set_ylabel("PSD (dB)", fontsize=13)
        ax.set_title(f"IC-EMG PSD - {rat}  (IC {emg_idx}, first hour)", fontsize=14, pad=4)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(25))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
        ax.tick_params(labelsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="both", color="#eeeeee", lw=0.6)
        ax.legend(fontsize=9, framealpha=0)
        fig.tight_layout()
        out_fig3 = fig_dir / "IC_EMG_psd.png"
        fig.savefig(out_fig3, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: {out_fig3}")

    print(">>> Validation figures done.")


if __name__ == "__main__":
    main()
