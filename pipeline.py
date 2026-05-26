"""
IC-EMG Pipeline — Stage 1 reproduction of Osanai et al. 2023 (Cell Reports Methods)

Extracts an EMG-proxy signal (IC-EMG) from multichannel LFP via extended infomax ICA,
with no direct EMG recording.  Data: SpikeGLX Neuropixels 2.0 4-shank, rat MS18.

Run with defaults (30-min window, pooled ICA):
    python pipeline.py

Custom window:
    python pipeline.py --t_start 3600 --duration 3600

Per-shank ICA (not recommended — see step2 for rationale):
    python pipeline.py --per_shank
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

from src.step1_load      import load_and_preprocess
from src.step2_geometry  import get_retained_channel_ids, parse_geometry_and_subsample
from src.step3_bad_channels import detect_and_remove_bad_channels
from src.step4_ica       import run_ica
from src.step5_identify  import identify_ic_emg
from src.step6_envelope  import compute_envelope
from src.step7_diagnostics import run_diagnostics
from src.step8_save      import save_outputs

# --------------------------------------------------------------------------
# Per-rat configuration — add a new entry here for each rat
# --------------------------------------------------------------------------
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

DATA_BIN    = str(RAT_DB[rat]["bin"])
DATA_META   = str(RAT_DB[rat]["meta"])
RESULTS_DIR = RAT_ROOT / rat / "IC-EMG"


def run_pipeline(
    bin_path:          str   = DATA_BIN,
    meta_path:         str   = DATA_META,
    results_dir:       Path  = RESULTS_DIR,
    t_start_s:         float = 0.0,
    duration_s:        float = 1800.0,   # 30 min default for development
    target_spacing_um: float = 240.0,
    pooled_ica:        bool  = True,
    ica_fit_s:         float = 3600.0,   # 1 hour for unmixing estimation
):
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np

    run_start  = time.perf_counter()
    run_ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    step_times = {}
    report     = {"timestamp": run_ts, "bin_path": str(bin_path),
                  "t_start_s": t_start_s, "duration_s": duration_s}

    print("=" * 64)
    print("  IC-EMG PIPELINE — Osanai et al. 2023, Stage 1")
    print(f"  Started  : {run_ts}")
    print(f"  Window   : {t_start_s / 3600:.2f} h + {duration_s / 60:.0f} min")
    print(f"  Spacing  : ~{target_spacing_um:.0f} µm  |  ICA: "
          f"{'pooled (all shanks)' if pooled_ica else 'per-shank'}")
    print("=" * 64 + "\n")

    # ------------------------------------------------------------------
    # Step 2a: Parse geometry FIRST — get retained channel IDs before
    #          loading data, so we only load ~128 channels instead of 384.
    #          (Loading all 384 at once requires ~6.4 GB.)
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    retained_ids, positions, shank_labels = get_retained_channel_ids(
        bin_path, meta_path, target_spacing_um=target_spacing_um,
    )
    step_times["step2a_geometry"] = time.perf_counter() - _t

    # ------------------------------------------------------------------
    # Step 1: Load & preprocess — only the retained channels
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    data, fs, _ = load_and_preprocess(
        bin_path, meta_path, t_start_s, duration_s,
        channel_ids=retained_ids,
    )
    step_times["step1_load"] = time.perf_counter() - _t
    report["n_retained"] = len(retained_ids)
    report["fs"] = fs
    print(f"  ↳ Step 1 done in {step_times['step1_load']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 2b: Figure + ICA strategy note (data already subsampled)
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    data, retained_ids, positions, shank_labels = parse_geometry_and_subsample(
        data, retained_ids, positions, shank_labels, meta_path,
        target_spacing_um=target_spacing_um,
        figures_dir=figures_dir,
        pooled=pooled_ica,
    )
    step_times["step2b_layout"] = time.perf_counter() - _t
    print(f"  ↳ Step 2 done in {step_times['step2a_geometry'] + step_times['step2b_layout']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 3: Bad-channel removal (Osanai: most critical step)
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    data_clean, good_ids, bad_ids, bad_details = detect_and_remove_bad_channels(
        data, retained_ids, fs, figures_dir,
    )
    step_times["step3_bad_ch"] = time.perf_counter() - _t
    report["n_bad"]      = len(bad_ids)
    report["bad_details"] = bad_details
    report["n_good"]     = len(good_ids)
    print(f"  ↳ Step 3 done in {step_times['step3_bad_ch']:.1f} s\n")

    # Align positions and shank_labels to the surviving channels
    good_mask_arr      = np.array([ch in good_ids for ch in retained_ids])
    positions_clean    = positions[good_mask_arr]
    shank_labels_clean = shank_labels[good_mask_arr]
    del data

    # ------------------------------------------------------------------
    # Step 4: Extended infomax ICA (fit on 4-min epoch, apply to full)
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    mixing, unmixing, ic_signals = run_ica(data_clean, fs, fit_duration_s=ica_fit_s)
    step_times["step4_ica"] = time.perf_counter() - _t
    report["n_components"] = ic_signals.shape[0]
    report["n_channels_ica"] = data_clean.shape[0]
    print(f"  ↳ Step 4 done in {step_times['step4_ica']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 5: Identify IC-EMG component
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    emg_idx, ic_stats = identify_ic_emg(ic_signals, mixing, fs)
    step_times["step5_identify"] = time.perf_counter() - _t
    report["emg_idx"]  = emg_idx
    report["ic_stats"] = ic_stats
    print(f"  ↳ Step 5 done in {step_times['step5_identify']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 6: Amplitude envelope
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    envelope, envelope_fs = compute_envelope(ic_signals[emg_idx], fs)
    step_times["step6_envelope"] = time.perf_counter() - _t
    print(f"  ↳ Step 6 done in {step_times['step6_envelope']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 7: Diagnostics & quality report
    # ------------------------------------------------------------------
    _t = time.perf_counter()
    run_diagnostics(
        ic_signals     = ic_signals,
        mixing         = mixing,
        emg_idx        = emg_idx,
        ic_stats       = ic_stats,
        data_clean     = data_clean,
        channel_ids    = good_ids,
        positions      = positions_clean,
        shank_labels   = shank_labels_clean,
        fs             = fs,
        envelope       = envelope,
        envelope_fs    = envelope_fs,
        figures_dir    = figures_dir,
    )
    step_times["step7_diagnostics"] = time.perf_counter() - _t
    print(f"  ↳ Step 7 done in {step_times['step7_diagnostics']:.1f} s\n")

    # ------------------------------------------------------------------
    # Step 8: Save outputs
    # ------------------------------------------------------------------
    # Normalise the weight vector before saving (Osanai convention)
    w = mixing[:, emg_idx].copy()
    mx = np.max(np.abs(w))
    if mx > 0:
        w /= mx
    if w.mean() < 0:
        w = -w

    _t = time.perf_counter()
    save_outputs(
        ic_emg_signal    = ic_signals[emg_idx],
        ic_emg_weights   = w,
        ic_emg_unmixing  = unmixing[emg_idx],   # unmixing row — apply to new data to get IC-EMG
        envelope         = envelope,
        fs               = fs,
        envelope_fs      = envelope_fs,
        emg_idx          = emg_idx,
        ic_stats         = ic_stats,
        results_dir      = results_dir,
    )
    step_times["step8_save"] = time.perf_counter() - _t

    total_elapsed = time.perf_counter() - run_start
    step_times["total"] = total_elapsed

    # ------------------------------------------------------------------
    # Save human-readable summary report
    # ------------------------------------------------------------------
    _save_summary(report, step_times, target_spacing_um, ica_fit_s, results_dir)

    print("\n" + "=" * 64)
    print("  Pipeline complete.")
    print(f"  Total elapsed : {total_elapsed:.1f} s  ({total_elapsed / 60:.1f} min)")
    print(f"  Results       : {results_dir}")
    print("=" * 64)


# --------------------------------------------------------------------------
# Summary report helper
# --------------------------------------------------------------------------

def _save_summary(report: dict, step_times: dict, spacing_um: float,
                  ica_fit_s: float, results_dir: Path) -> None:
    """Write results/pipeline_summary.txt with all key pipeline statistics."""
    ic_stats   = report.get("ic_stats", [])
    emg_idx    = report.get("emg_idx", -1)
    es         = ic_stats[emg_idx] if 0 <= emg_idx < len(ic_stats) else None
    n_uniform  = sum(1 for s in ic_stats if s.weight_sd < 0.1)
    bad_details = report.get("bad_details", [])

    lines = []
    lines.append("IC-EMG Pipeline — Run Summary")
    lines.append("=" * 62)
    lines.append(f"Generated    : {report.get('timestamp', '')}")
    lines.append(f"Data file    : {report.get('bin_path', '')}")
    t0, dur = report.get('t_start_s', 0), report.get('duration_s', 0)
    lines.append(f"Window       : {t0:.0f}–{t0 + dur:.0f} s  "
                 f"({dur / 60:.1f} min @ {report.get('fs', '?')} Hz)")
    lines.append("")

    lines.append("STEP 1 & 2: Load + geometry subsampling")
    lines.append(f"  Channels retained  : {report.get('n_retained', '?')}  "
                 f"(~{spacing_um:.0f} µm spacing)")
    t12 = step_times.get("step1_load", 0) + step_times.get("step2a_geometry", 0) \
        + step_times.get("step2b_layout", 0)
    lines.append(f"  Elapsed            : {t12:.1f} s")
    lines.append("")

    lines.append("STEP 3: Bad-channel removal")
    lines.append(f"  Flagged            : {report.get('n_bad', '?')} / "
                 f"{report.get('n_retained', '?')}")
    lines.append(f"  Remaining          : {report.get('n_good', '?')}")
    if bad_details:
        col_w = max(len(d['id']) for d in bad_details) + 2
        lines.append(f"  {'Channel':<{col_w}}  {'xcorr':>6}  {'RMS(µV)':>8}  "
                     f"{'LineRatio':>9}  Reason(s)")
        lines.append("  " + "-" * (col_w + 35))
        for d in bad_details:
            lines.append(f"  {d['id']:<{col_w}}  {d['xcorr']:>6.3f}  {d['rms']:>8.1f}  "
                         f"{d['line_ratio']:>9.3f}  {'; '.join(d['reasons'])}")
    else:
        lines.append("  (no bad channels detected)")
    lines.append(f"  Elapsed            : {step_times.get('step3_bad_ch', 0):.1f} s")
    lines.append("")

    n_ch_ica   = report.get("n_channels_ica", "?")
    n_comp     = report.get("n_components", "?")
    rank_note  = ("  (capped to data rank — rank-deficient LFP, normal)"
                  if isinstance(n_comp, int) and isinstance(n_ch_ica, int)
                  and n_comp < n_ch_ica else "")
    lines.append("STEP 4: ICA")
    lines.append(f"  n_channels         : {n_ch_ica}")
    lines.append(f"  n_components used  : {n_comp}{rank_note}")
    lines.append(f"  Fit epoch          : {ica_fit_s / 60:.1f} min")
    lines.append(f"  Elapsed            : {step_times.get('step4_ica', 0):.1f} s")
    lines.append("")

    lines.append("STEP 5: IC-EMG identification")
    if es is not None:
        sd_pass   = "PASS" if es.weight_sd < 0.1 else "FAIL"
        emg_pass  = ("PASS — local peak above 100 Hz floor" if es.psd_peak_in_emg_band
                     else "FAIL — peak at 100 Hz floor (pure 1/f rolloff)")
        unif_ok   = "OK" if n_uniform == 1 else f"*** FAIL — {n_uniform} uniform ICs (revisit Steps 2-3)"
        lines.append(f"  IC-EMG index       : IC {emg_idx}")
        lines.append(f"  Weight SD          : {es.weight_sd:.4f}  (< 0.10 → {sd_pass})")
        lines.append(f"  Abs PSD peak       : {es.psd_peak_hz:.1f} Hz  (informational — always low-freq for LFP)")
        lines.append(f"  EMG-band peak      : {es.emg_band_peak_hz:.1f} Hz  ({emg_pass})")
        lines.append(f"  Amplitude ratio    : {es.amplitude_ratio:.3f}")
        lines.append(f"  Uniform ICs (n)    : {n_uniform}  ({unif_ok})")
    lines.append(f"  Elapsed            : {step_times.get('step5_identify', 0):.1f} s")
    lines.append("")

    lines.append("OVERALL QUALITY")
    if es is not None:
        lines.append(f"  Weight SD          : {'PASS' if es.weight_sd < 0.1 else 'FAIL'}")
        lines.append(f"  EMG band ratio     : {'PASS' if es.psd_peak_in_emg_band else 'FAIL'}")
        lines.append(f"  Uniform IC count   : {'PASS' if n_uniform == 1 else 'FAIL'}")
    lines.append(f"  Total elapsed      : {step_times.get('total', 0):.1f} s  "
                 f"({step_times.get('total', 0) / 60:.1f} min)")
    lines.append("=" * 62)

    out = results_dir / "pipeline_summary.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summary] Report saved → {out}")


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IC-EMG Pipeline — Osanai et al. 2023 Stage 1 reproduction"
    )
    parser.add_argument(
        "--t_start",  type=float, default=0.0,
        help="Start time in seconds (default 0)",
    )
    parser.add_argument(
        "--duration", type=float, default=1800.0,
        help="Window length in seconds (default 1800 = 30 min)",
    )
    parser.add_argument(
        "--spacing",  type=float, default=240.0,
        help="Target spatial subsampling spacing in µm (default 50)",
    )
    parser.add_argument(
        "--ica_fit",  type=float, default=3600.0,
        help="Duration (s) of epoch used to fit ICA unmixing matrix (default 3600 = 1 hour)",
    )
    parser.add_argument(
        "--per_shank", action="store_true",
        help="Run ICA per shank instead of pooled (not recommended — see step2 for rationale)",
    )
    parser.add_argument(
        "--bin",  default=DATA_BIN,  help="Path to .lf.bin file",
    )
    parser.add_argument(
        "--meta", default=DATA_META, help="Path to .lf.meta file",
    )
    parser.add_argument(
        "--results", default=str(RESULTS_DIR), help="Output directory",
    )
    args = parser.parse_args()

    run_pipeline(
        bin_path          = args.bin,
        meta_path         = args.meta,
        results_dir       = Path(args.results),
        t_start_s         = args.t_start,
        duration_s        = args.duration,
        target_spacing_um = args.spacing,
        pooled_ica        = not args.per_shank,
        ica_fit_s         = args.ica_fit,
    )
