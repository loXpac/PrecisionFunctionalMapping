import time
import warnings
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.signal import butter, filtfilt

warnings.filterwarnings("ignore", category=UserWarning, module="nibabel")

# Connectome Workbench location — configurable via WB_COMMAND env var (.env).
from neurox_config import WB_COMMAND


def make_temporal_mask(
    tsv_path: Path,
    fd_threshold: float = 0.4,
    frames_before: int  = 0,
    frames_after: int   = 0,
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(tsv_path, sep="\t")
    fd = df["framewise_displacement"].to_numpy(dtype=float)
    n  = len(fd)
    bad = (fd > fd_threshold) | np.isnan(fd)
    if frames_before > 0 or frames_after > 0:
        for idx in np.where(bad.copy())[0]:
            lo = max(0, idx - frames_before)
            hi = min(n - 1, idx + frames_after)
            bad[lo : hi + 1] = True
    fd_plot = np.where(np.isnan(fd), 0.0, fd)
    return ~bad, fd_plot


def load_cifti(cifti_path: Path) -> tuple[np.ndarray, object]:
    img  = nib.load(str(cifti_path))
    data = img.get_fdata(dtype=np.float32).T   # (n_gray, n_t)
    return data, img


def demean_detrend(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n_t    = data.shape[1]
    t      = np.arange(n_t, dtype=np.float64)
    A      = np.column_stack([np.ones(n_t), t])
    A_good = A[mask]
    betas, _, _, _ = np.linalg.lstsq(A_good, data[:, mask].T, rcond=None)
    trend  = (A @ betas).T
    return data - trend


_BASE_SIGNALS = [
    "global_signal", "csf", "white_matter",
    "trans_x", "trans_y", "trans_z",
    "rot_x",   "rot_y",   "rot_z",
]


def build_36_model(tsv_path: Path, no_gsr: bool = False) -> pd.DataFrame:
    df      = pd.read_csv(tsv_path, sep="\t")
    signals = [s for s in _BASE_SIGNALS if not (no_gsr and s == "global_signal")]
    cols = {}
    for base in signals:
        x = df[base].to_numpy(dtype=float)
        cols[f"{base}__base"] = x

        deriv_col = f"{base}_derivative1"
        dx = df[deriv_col].to_numpy(dtype=float) if deriv_col in df.columns \
             else np.concatenate([[0.0], np.diff(x)])
        dx[np.isnan(dx)] = 0.0
        cols[f"{base}__deriv"] = dx

        sq_col = f"{base}_power2"
        cols[f"{base}__sq"] = df[sq_col].to_numpy(dtype=float) \
                              if sq_col in df.columns else x ** 2

        dsq_col = f"{base}_derivative1_power2"
        dsq = df[dsq_col].to_numpy(dtype=float) if dsq_col in df.columns else dx ** 2
        dsq[np.isnan(dsq)] = 0.0
        cols[f"{base}__deriv_sq"] = dsq

    model = pd.DataFrame(cols).fillna(0.0)
    assert model.shape[1] in (32, 36), f"Unexpected model shape: {model.shape}"
    return model


def nuisance_regression(
    data: np.ndarray,
    confounds: pd.DataFrame,
    mask: np.ndarray,
) -> np.ndarray:
    X      = confounds.to_numpy(dtype=np.float64)
    X_good = X[mask]
    betas, _, _, _ = np.linalg.lstsq(X_good, data[:, mask].T, rcond=None)
    residuals = data - (X @ betas).T
    return residuals.astype(np.float32)


def interpolate_lsse(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n_gray, n_t = data.shape
    t = np.arange(n_t, dtype=np.float64)
    basis_cols = [np.ones(n_t)]
    for k in range(1, n_t // 2):
        angle = 2.0 * np.pi * k * t / n_t
        basis_cols.append(np.cos(angle))
        basis_cols.append(np.sin(angle))
    if n_t % 2 == 0:
        basis_cols.append(np.cos(np.pi * t))
    A      = np.column_stack(basis_cols)
    A_good = A[mask]
    betas, _, _, _ = np.linalg.lstsq(A_good, data[:, mask].T, rcond=None)
    data_interp = (A @ betas).T
    data_interp[:, mask] = data[:, mask]
    return data_interp.astype(np.float32)


def bandpass_filter(
    data: np.ndarray,
    tr: float,
    lo_hz: float = 0.009,
    hi_hz: float = 0.080,
    order: int   = 1,
) -> np.ndarray:
    nyq  = 0.5 / tr
    lo_n = lo_hz / nyq
    hi_n = hi_hz / nyq
    if lo_n <= 0 or hi_n >= 1.0:
        raise ValueError(
            f"Cutoffs [{lo_hz}, {hi_hz}] Hz outside valid range for TR={tr}s "
            f"(Nyquist={nyq:.4f} Hz)."
        )
    b, a = butter(order, [lo_n, hi_n], btype="band")
    return filtfilt(b, a, data, axis=1).astype(np.float32)


def save_cifti(data: np.ndarray, template_img, out_path: Path) -> None:
    series_ax = template_img.header.get_axis(0)
    brain_ax  = template_img.header.get_axis(1)
    new_series = nib.cifti2.SeriesAxis(
        start=series_ax.start, step=series_ax.step,
        size=data.shape[1], unit=series_ax.unit,
    )
    new_img = nib.Cifti2Image(
        dataobj=data.T.astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((new_series, brain_ax)),
    )
    new_img.to_filename(str(out_path))


def geodesic_smooth(
    cifti_in:   Path,
    surf_left:  Path,
    surf_right: Path,
    cifti_out:  Path,
    sigma_mm:   float = 2.55,
    wb_command: str   = WB_COMMAND,
) -> None:
    for label, path in [("Input CIFTI", cifti_in),
                        ("Left surf",   surf_left),
                        ("Right surf",  surf_right)]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    cmd = [
        wb_command, "-cifti-smoothing",
        str(cifti_in),
        str(sigma_mm), str(sigma_mm),
        "COLUMN",
        str(cifti_out),
        "-left-surface",  str(surf_left),
        "-right-surface", str(surf_right),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"wb_command failed (exit {result.returncode}):\n"
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )


def run_msc_pipeline(
    cifti_path:      Path,
    confounds_path:  Path,
    surf_left:       Path,
    surf_right:      Path,
    out_cifti:       Path,
    out_smooth:      Path,
    tr:              float = 1.0,
    fd_threshold:    float = 0.4,
    frames_before:   int   = 0,
    frames_after:    int   = 0,
    no_gsr:          bool  = False,
    bandpass_lo:     float = 0.009,
    bandpass_hi:     float = 0.080,
    filter_order:    int   = 1,
    smooth_sigma_mm: float = 2.55,
    wb_command:      str   = WB_COMMAND,
) -> dict:
    t0 = time.time()

    print("[Step 1] Temporal masking ...")
    mask, _ = make_temporal_mask(confounds_path, fd_threshold, frames_before, frames_after)

    print("[Step 2] Loading CIFTI + demean/detrend ...")
    data, template = load_cifti(cifti_path)
    data = demean_detrend(data, mask)

    print("[Step 3] Building 36-parameter Volterra regressors ...")
    X36 = build_36_model(confounds_path, no_gsr=no_gsr)

    print("[Step 4] Nuisance regression ...")
    resid = nuisance_regression(data, X36, mask)

    print("[Step 5] LSSE interpolation over censored frames ...")
    resid = interpolate_lsse(resid, mask)

    print("[Step 6] Bandpass filtering ...")
    resid = bandpass_filter(resid, tr, bandpass_lo, bandpass_hi, filter_order)

    print("[Step 7] Post-filter demean/detrend ...")
    resid = demean_detrend(resid, mask)

    print("[Step 8] Applying temporal mask + saving CIFTI ...")
    clean = resid[:, mask]
    out_cifti.parent.mkdir(parents=True, exist_ok=True)
    save_cifti(clean, template, out_cifti)

    print(f"[Step 9] Geodesic smoothing (σ = {smooth_sigma_mm} mm) ...")
    geodesic_smooth(
        cifti_in=out_cifti, surf_left=surf_left, surf_right=surf_right,
        cifti_out=out_smooth, sigma_mm=smooth_sigma_mm, wb_command=wb_command,
    )

    elapsed = time.time() - t0
    summary = {
        "subject":         cifti_path.name.split("_")[0],
        "n_frames_total":  int(len(mask)),
        "n_frames_good":   int(mask.sum()),
        "pct_retained":    float(100 * mask.sum() / len(mask)),
        "n_regressors":    int(X36.shape[1]),
        "smooth_sigma_mm": smooth_sigma_mm,
        "out_cifti":       str(out_cifti),
        "out_smooth":      str(out_smooth),
        "elapsed_sec":     round(elapsed, 1),
    }
    print(f"\nDone in {elapsed:.1f} s  ({summary['pct_retained']:.1f}% frames retained)")
    return summary
