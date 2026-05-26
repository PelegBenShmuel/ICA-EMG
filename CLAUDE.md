# IC-EMG Pipeline Project

## Goal
Reproduce Stage 1 of Osanai et al. 2023 (Cell Reports Methods) — extract an
EMG-proxy signal (IC-EMG) from multichannel LFP via extended infomax ICA, with
no direct EMG recording. Later: Stage 2, sleep-state scoring (Watson et al. 2016).

## Language / tools
- Python. ICA via MNE-Python extended infomax. Loading via SpikeInterface.
- Do NOT use FastICA — wrong algorithm for this reproduction.

## Data
- SpikeGLX, Neuropixels 2.0 single-shank, rat gustatory cortex.
- File: D:\Peleg\MS18\MS18_Ext2End_v3_g0_t0.imec0.lf.bin
- Meta: D:\Peleg\MS18\MS18_Ext2End_v3_g0_t0.imec0.lf.meta
- 385 channels = 384 LFP + 1 sync (exclude sync). Fs about 2499.93 Hz. ~23 h recording.
- Reference: external REF + GND tied to posterior cerebellar skull screw (confirmed).
- Geometry: 4 columns × ~96 rows, 20 µm row spacing. Single shank.

## Key constraint
Single shank with 4 columns at 20 µm row spacing. Subsampling to ~240 µm (every 12th
row) gives ~32 channels with low inter-channel correlation, sufficient rank for ICA,
and enough spatial coverage to assess weight uniformity. Using 50 µm (128 channels)
gave rank 11–13 — too low for ICA to separate EMG from LFP.

## ICA strategy
Single shank — ICA run on all retained channels pooled. IC-EMG signature is a weight
vector that is flat (uniform) across all channels along the shank, since the EMG enters
via the skull-screw reference equally on every channel.

## Pipeline structure
Entry point: pipeline.py  (run with `python pipeline.py`)
Source modules in src/:
  step1_load.py         — SpikeInterface load, µV scaling, 0.1-500 Hz BP, resample 2 kHz
  step2_geometry.py     — parse NP2.0 geometry, subsample to ~50 µm, layout figure
  step3_bad_channels.py — xcorr / RMS / line-noise flagging, channel overview figure
  step4_ica.py          — extended infomax ICA (MNE), fit 4-min epoch, apply to window
  step5_identify.py     — weight SD / PSD peak criteria, IC-EMG selection
  step6_envelope.py     — 50-500 Hz BP, 100 ms RMS windows, z-score
  step7_diagnostics.py  — 5-panel diagnostic figure + printed quality summary
  step8_save.py         — .npy + .csv output to results/

## Outputs
results/IC_EMG_signal.npy    — raw IC-EMG time series (float32, @ 2 kHz)
results/IC_EMG_weights.npy   — normalised weight vector
results/IC_EMG_envelope.npy  — z-scored RMS envelope (@ 10 Hz)
results/IC_EMG_metadata.csv  — per-component statistics for all ICs
results/figures/             — step2 layout, step3 bad-channel overview, step7 diagnostics