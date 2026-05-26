"""
Step 2 — Channel Geometry & Spatial Subsampling
(Osanai §Methods: "spatial subsampling to reduce inter-electrode spacing")

NP 2.0 4-shank channels are ~15 µm apart vertically. Keeping all channels before ICA
causes ghost-component overfitting — ICA finds "components" that are just linear
combinations of heavily correlated neighbours (Osanai documented failure mode).
Subsampling to ~50 µm effective spacing prevents this.

ICA STRATEGY NOTE
-----------------
Default: pooled ICA across all 4 shanks.

Rationale (from user / Osanai §Methods):
  The IC-EMG signal enters via the external skull-screw reference and is therefore
  common to ALL channels on ALL shanks. Its defining signature is a weight distribution
  uniform across the entire probe. Per-shank ICA would produce 4 separate components
  and lose the cross-probe uniformity check that distinguishes IC-EMG from local LFP
  artifacts (localized, non-uniform weights). Pooling all shanks gives ICA the structure
  it needs to separate the global EMG from shank-local LFP. Use --per_shank only for
  exploratory comparison.
"""

import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path



def get_retained_channel_ids(
    bin_path: str,
    meta_path: str,
    target_spacing_um: float = 50.0,
) -> tuple:
    """
    Parse probe geometry directly from the .lf.meta file and return the channel IDs
    (and positions) to retain, WITHOUT loading any data.  Call before
    load_and_preprocess so that only ~128 channels are loaded instead of all 384.

    Returns
    -------
    retained_ids  : list[str]   SpikeInterface channel IDs to pass to get_traces()
    positions     : (n_retained, 2) float32  [x, y] µm
    shank_labels  : (n_retained,) int
    """
    positions_all, shank_ids_all, si_channel_ids = _get_geometry_from_meta(meta_path)
    n_ch = len(si_channel_ids)

    retained_mask = np.zeros(n_ch, dtype=bool)
    unique_shanks = np.unique(shank_ids_all)
    print(f"[Step 2] Probe: {len(unique_shanks)} shank(s), {n_ch} connected channels total")

    for shank in unique_shanks:
        idx_shank      = np.where(shank_ids_all == shank)[0]
        y_vals         = positions_all[idx_shank, 1]
        unique_y       = np.unique(y_vals)
        actual_spacing = float(np.median(np.diff(unique_y))) if len(unique_y) > 1 else 15.0
        # Use ceil so effective spacing >= target (avoids under-subsampling dense grids)
        step = max(1, int(np.ceil(target_spacing_um / actual_spacing)))
        # Keep all channels at every step-th unique y-level (preserves all columns per row)
        retained_y = set(unique_y[::step].tolist())
        kept = idx_shank[np.isin(y_vals, list(retained_y))]
        retained_mask[kept] = True
        n_rows_kept = len(retained_y)
        n_cols      = len(np.unique(positions_all[idx_shank, 0]))
        print(f"  Shank {shank}: row spacing ~{actual_spacing:.0f} um x {n_cols} cols, "
              f"keep every {step} rows -> {len(kept)}/{len(idx_shank)} channels  "
              f"({n_rows_kept} rows x {n_cols} cols, eff. spacing ~{step*actual_spacing:.0f} um)")

    retained_idx   = np.where(retained_mask)[0]
    retained_ids   = [si_channel_ids[i] for i in retained_idx]
    positions      = positions_all[retained_idx].astype(np.float32)
    shank_labels   = shank_ids_all[retained_idx]

    print(f"[Step 2] Retained {len(retained_idx)}/{n_ch} channels  "
          f"(target ≈ {target_spacing_um:.0f} µm)")
    return retained_ids, positions, shank_labels


def parse_geometry_and_subsample(
    data: np.ndarray,
    channel_ids: list,
    positions: np.ndarray,
    shank_labels: np.ndarray,
    meta_path: str,
    target_spacing_um: float = 50.0,
    figures_dir: Path = None,
    pooled: bool = True,
) -> tuple:
    """
    Parse NP 2.0 probe geometry and subsample channels to ~target_spacing_um.

    Osanai §Methods: "Electrodes were spatially subsampled to approximately 50 µm
    inter-electrode spacing prior to ICA to avoid overfitting of correlated channels."

    Parameters
    ----------
    data              : (n_channels, n_samples) µV
    channel_ids       : list[str] matching data rows (sync already excluded)
    bin_path          : .lf.bin path (used to re-open recording for geometry only)
    target_spacing_um : target vertical spacing in µm (default 50)
    figures_dir       : where to save the layout figure
    pooled            : if True (default), run ICA across all shanks jointly

    Returns
    -------
    data_sub      : (n_retained, n_samples)
    retained_ids  : list[str]
    positions     : (n_retained, 2) float32  [x, y] in µm
    shank_labels  : (n_retained,) int  shank index per retained channel
    """
    # Data is already subsampled to the retained channels (loaded that way in step 1).
    # This function now just handles the figure and ICA strategy note.
    n_ch          = data.shape[0]
    unique_shanks = np.unique(shank_labels)

    print(f"[Step 2] {n_ch} channels loaded (pre-subsampled to ~{target_spacing_um:.0f} µm spacing)")
    _print_ica_strategy(pooled, unique_shanks)

    if figures_dir is not None:
        positions_all, shank_ids_all, si_ids_all = _get_geometry_from_meta(meta_path)
        ch_id_set    = set(channel_ids)
        retained_idx = np.array([i for i, cid in enumerate(si_ids_all) if cid in ch_id_set])
        _plot_layout(positions_all, shank_ids_all, retained_idx, unique_shanks, figures_dir)

    return data, channel_ids, positions, shank_labels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_geometry_from_meta(meta_path: str):
    """
    Parse probe geometry directly from the snsGeomMap field in a SpikeGLX .meta file.
    Bypasses probeinterface read_spikeglx, which fails when snsSaveChanSubset is offset
    (e.g. '384:768' for an LF-only recording on NP 2.0).

    The snsGeomMap entry order is the file-local channel order (LF0, LF1, ...).
    SpikeInterface assigns IDs as '{stream}#LF{i}', e.g. 'imec0.lf#LF0'.

    Returns
    -------
    positions_all  : (n_connected, 2) float32 — [x, y] µm
    shank_ids_all  : (n_connected,) int        — shank index (0-based)
    si_channel_ids : list[str]                 — SpikeInterface channel IDs
    """
    import re
    from probeinterface import parse_spikeglx_meta

    meta     = parse_spikeglx_meta(str(meta_path))
    geom_str = meta["snsGeomMap"]

    # Site entries: (shank:x:y:connected), one per saved LF channel (sync excluded)
    entries = re.findall(r'\(([^)]+)\)', geom_str)[1:]   # [1:] skips the header tuple

    positions  = []
    shank_ids  = []
    file_indices = []
    for file_idx, e in enumerate(entries):
        parts = e.split(":")
        if len(parts) != 4:
            continue
        sh, x, y, on = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        if on:                   # skip the one disconnected/reference channel
            positions.append((float(x), float(y)))
            shank_ids.append(sh)
            file_indices.append(file_idx)

    positions_all = np.array(positions, dtype=np.float32)
    shank_ids_all = np.array(shank_ids, dtype=int)

    # Stream name from meta filename: *_g0_t0.imec0.lf.meta → imec0.lf
    stream_name   = ".".join(Path(meta_path).stem.split(".")[-2:])
    si_channel_ids = [f"{stream_name}#LF{i}" for i in file_indices]

    return positions_all, shank_ids_all, si_channel_ids


def _print_ica_strategy(pooled: bool, unique_shanks):
    mode = "POOLED across all shanks" if pooled else "PER-SHANK"
    print(f"\n[Step 2] ICA mode: {mode}")
    if pooled:
        print(
            "  The IC-EMG enters via the skull-screw reference and appears on every\n"
            "  channel. Its defining signature is a weight vector that is flat across\n"
            "  all channels along the shank.\n"
        )
    else:
        warnings.warn(
            "Per-shank ICA selected. The cross-shank uniformity check for IC-EMG\n"
            "identification (Osanai criterion) will NOT be available. Not recommended.",
            UserWarning, stacklevel=3,
        )


def _plot_layout(positions_all, shank_ids_all, retained_idx, unique_shanks, figures_dir: Path):
    palette = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(6, 10))

    # All channels (grey)
    ax.scatter(positions_all[:, 0], positions_all[:, 1],
               c="#cccccc", s=10, zorder=1, label="All channels")

    # Retained channels coloured by shank
    for i, shank in enumerate(unique_shanks):
        idx_r = retained_idx[shank_ids_all[retained_idx] == shank]
        ax.scatter(positions_all[idx_r, 0], positions_all[idx_r, 1],
                   c=[palette[i % 10]], s=30, zorder=2, label=f"Shank {shank} (kept)")

    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("Step 2 — Channel layout\ngrey: all channels,  colour: retained for ICA")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    out = Path(figures_dir) / "step2_channel_layout.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[Step 2] Layout figure → {out}")


def _infer_stream_name(bin_path: Path) -> str:
    stem  = bin_path.stem
    parts = stem.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    raise ValueError(f"Cannot infer stream name from: {bin_path.name}")
