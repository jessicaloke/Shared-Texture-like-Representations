#!/usr/bin/env python3
"""
Noise ceiling convergence analysis matched to the manuscript ceiling procedure,
with defaults set to the manuscript's 0-500 ms AUC window while retaining the
correlation-distance EEG RDMs used in the original analysis code.

What this script matches
------------------------
For each convergence sample size N:
1. Draw a pool of N participants from the full dataset (without replacement).
2. Within that pool, draw `num_test_part` held-out test participants (without replacement).
3. Draw `num_test_stim` held-out test stimuli (without replacement).
4. Compute the upper noise ceiling exactly as in the analysis script:
      corr(test participant RDM, mean RDM across *all* participants in the sampled pool)
5. Compute the lower noise ceiling exactly as in the analysis script:
      corr(test participant RDM, mean RDM across *training* participants in the sampled pool)
6. Repeat over `num_cv` random folds and average across held-out participants and folds.
7. Integrate the resulting time course to obtain AUC.

Important notes
---------------
- EEG RDMs are built with correlation distance (`1 - np.corrcoef(...)`) to match
  the original analysis code.
- The AUC window defaults to the manuscript's 0-500 ms interval.
- Given epochs from -100 to 500 ms downsampled to 256 Hz, this corresponds to
  indices 26:154 (128 samples), which matches the manuscript description.
- AUC integration defaults to seconds (`dx = 1 / 256`) so the absolute AUC scale
  is on the same order as the manuscript values.

Outputs
-------
An .npz file containing:
    subsample_sizes               (n_sizes,)
    upper_auc                     (n_sizes, n_conditions, n_repeats)
    lower_auc                     (n_sizes, n_conditions, n_repeats)
    upper_timecourse              (n_sizes, n_conditions, n_time_used, n_repeats)
    lower_timecourse              (n_sizes, n_conditions, n_time_used, n_repeats)
    condition_names               (n_conditions,)
    time_indices                  (n_time_used,)
    time_ms                       (n_time_used,)
    metric                        scalar string
    num_cv, num_test_part, num_test_stim

Usage
-----
Run:
    python noise_ceiling_convergence_matched_cv.py --project_dir /path/to/study
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class Config:
    data_file: str = "preprocessed_eeg/eeg_occipital_trialaveraged.npy"
    output_file: str = "noise_ceiling_convergence_matched_0_500ms_corr.npz"
    triu_cache_file: Optional[str] = "eeg_triu_vectors_corr.npy"

    # Archived display labels; EEG axes are texture, object-only, original.
    condition_names: tuple[str, ...] = (
        "Texture-synthesized",
        "Original",
        "Object-only",
    )

    # Keep correlation distance to match TUX20_model_subs.py.
    metric: str = "correlation"  # {'correlation', 'cosine'}

    # Match manuscript CV procedure.
    num_test_stim: int = 100
    num_test_part: int = 15
    num_cv: int = 50

    # Re-run the full 50-fold procedure multiple times to quantify uncertainty.
    num_repeats: int = 30

    # Convergence over TOTAL available participants N.
    subsample_sizes: tuple[int, ...] = (20, 25, 30, 35, 40, 45, 52)

    # Timing metadata from the manuscript:
    # epochs: -100 to 500 ms, downsampled to 256 Hz.
    epoch_start_ms: float = -100.0
    sampling_rate_hz: float = 256.0
    analysis_start_ms: float = 0.0
    analysis_stop_ms: float = 500.0
    require_exact_128_poststim_samples: bool = True

    # Use seconds for trapezoidal integration so absolute AUC values are on the
    # same scale as the manuscript/table values.
    auc_dx: Optional[float] = None  # if None, uses 1 / sampling_rate_hz

    random_seed: int = 0
    save_plots: bool = True
    plot_prefix: str = "noise_ceiling_convergence_matched_0_500ms_corr"


CONFIG = Config()


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------






def compute_analysis_window(cfg: Config, n_time_total: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return manuscript-matched time indices, their times in ms, and AUC dx."""
    if cfg.metric not in {"correlation", "cosine"}:
        raise ValueError("metric must be 'correlation' or 'cosine'")

    dt_ms = 1000.0 / cfg.sampling_rate_hz
    time_ms_full = cfg.epoch_start_ms + np.arange(n_time_total) * dt_ms

    time_mask = (time_ms_full >= cfg.analysis_start_ms) & (time_ms_full <= cfg.analysis_stop_ms)
    time_indices = np.flatnonzero(time_mask)
    time_ms = time_ms_full[time_indices]

    if cfg.require_exact_128_poststim_samples and len(time_indices) != 128:
        raise ValueError(
            "Expected exactly 128 post-stimulus samples for the manuscript 0-500 ms window, "
            f"but found {len(time_indices)}. Check epoch_start_ms, sampling_rate_hz, and n_time_total={n_time_total}."
        )

    auc_dx = cfg.auc_dx if cfg.auc_dx is not None else (1.0 / cfg.sampling_rate_hz)
    return time_indices, time_ms, auc_dx



def validate_config(cfg: Config, n_subs_total: int, n_time_total: int) -> tuple[np.ndarray, np.ndarray, float]:
    subsample_sizes = np.asarray(cfg.subsample_sizes, dtype=int)

    if np.any(subsample_sizes > n_subs_total):
        raise ValueError(
            f"All subsample sizes must be <= total participants ({n_subs_total})."
        )
    if np.any(subsample_sizes <= cfg.num_test_part):
        raise ValueError(
            "Each subsample size must be > num_test_part so that lower ceilings have at least one training participant."
        )
    if cfg.num_test_stim <= 1:
        raise ValueError("num_test_stim must be > 1")
    if cfg.num_cv < 1 or cfg.num_repeats < 1:
        raise ValueError("num_cv and num_repeats must be >= 1")

    time_indices, time_ms, auc_dx = compute_analysis_window(cfg, n_time_total=n_time_total)
    return time_indices, time_ms, auc_dx


# -----------------------------------------------------------------------------
# RDM preprocessing
# -----------------------------------------------------------------------------


def normalize_patterns(x: np.ndarray, metric: str) -> np.ndarray:
    """
    Normalize stimulus x electrode patterns so that dot products recover either:
    - row-wise Pearson correlation  (metric='correlation')
    - row-wise cosine similarity    (metric='cosine')

    Parameters
    ----------
    x : ndarray, shape (n_stim, n_features)
    metric : {'correlation', 'cosine'}
    """
    x = np.asarray(x, dtype=np.float32)

    if metric == "correlation":
        x = x - np.nanmean(x, axis=1, keepdims=True)
    elif metric != "cosine":
        raise ValueError("Unsupported metric")

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)

    out = np.full_like(x, np.nan, dtype=np.float32)
    out[valid] = x[valid] / norms[valid]
    return out



def precompute_triu_vectors(
    all_data: np.ndarray,
    metric: str,
    cache_file: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute the upper-triangle distance vectors for every condition, timepoint, participant.

    Returns
    -------
    triu_vecs : ndarray, shape (n_cond, n_pairs, n_time, n_subs)
    pair_r    : ndarray, row indices for the full upper triangle
    pair_c    : ndarray, col indices for the full upper triangle
    """
    n_cond, n_stim, _, n_time, n_subs = all_data.shape
    pair_r, pair_c = np.triu_indices(n_stim, 1)
    shape = (n_cond, len(pair_r), n_time, n_subs)

    if cache_file is not None and os.path.exists(cache_file):
        triu_vecs = np.load(cache_file, mmap_mode="r")
        if tuple(triu_vecs.shape) != shape:
            raise ValueError(
                f"Cached triu vectors have shape {triu_vecs.shape}, expected {shape}. "
                "Delete the cache or use a different cache filename."
            )
        return triu_vecs, pair_r, pair_c

    if cache_file is not None:
        triu_vecs = np.lib.format.open_memmap(
            cache_file, mode="w+", dtype=np.float32, shape=shape
        )
    else:
        triu_vecs = np.empty(shape, dtype=np.float32)

    desc = f"Precomputing upper-triangle vectors ({metric} distance)"
    for pp in tqdm(range(n_subs), desc=desc):
        for c in range(n_cond):
            for t in range(n_time):
                patterns = all_data[c, :, :, t, pp]  # (n_stim, n_elec)
                if np.isnan(patterns).any():
                    triu_vecs[c, :, t, pp] = np.nan
                    continue

                x_norm = normalize_patterns(patterns, metric=metric)
                sim_vec = np.einsum(
                    "ij,ij->i",
                    x_norm[pair_r],
                    x_norm[pair_c],
                    optimize=True,
                )
                triu_vecs[c, :, t, pp] = 1.0 - sim_vec

    if cache_file is not None:
        del triu_vecs
        triu_vecs = np.load(cache_file, mmap_mode="r")

    return triu_vecs, pair_r, pair_c


# -----------------------------------------------------------------------------
# Ceiling computation
# -----------------------------------------------------------------------------


def stimulus_pair_index(test_stim: np.ndarray, pair_r: np.ndarray, pair_c: np.ndarray) -> np.ndarray:
    """Return indices of full-dataset upper-triangle pairs that fall within `test_stim`."""
    n_stim_total = max(pair_r.max(), pair_c.max()) + 1
    test_mask = np.zeros(n_stim_total, dtype=bool)
    test_mask[test_stim] = True
    return np.flatnonzero(test_mask[pair_r] & test_mask[pair_c])



def corr_over_pairs(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Pearson correlation across the pair dimension.

    Parameters
    ----------
    ref    : ndarray, shape (n_cond, n_pairs, n_time, 1 or n_pp)
    target : ndarray, shape (n_cond, n_pairs, n_time, n_pp)

    Returns
    -------
    corr : ndarray, shape (n_cond, n_time, n_pp)
    """
    mask = np.isfinite(ref) & np.isfinite(target)
    n = mask.sum(axis=1, keepdims=True)

    ref0 = np.where(mask, ref, 0.0)
    target0 = np.where(mask, target, 0.0)

    ref_mean = ref0.sum(axis=1, keepdims=True) / np.maximum(n, 1)
    target_mean = target0.sum(axis=1, keepdims=True) / np.maximum(n, 1)

    ref_c = np.where(mask, ref - ref_mean, 0.0)
    target_c = np.where(mask, target - target_mean, 0.0)

    num = np.sum(ref_c * target_c, axis=1)
    den = np.sqrt(np.sum(ref_c ** 2, axis=1) * np.sum(target_c ** 2, axis=1))

    out = num / den
    out[(den == 0) | (n[:, 0, :, :] < 2)] = np.nan
    return out



def compute_fold_bounds(
    triu_vecs: np.ndarray,
    pair_idx: np.ndarray,
    pool_part_idx: np.ndarray,
    test_part_local_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute upper and lower ceiling time courses for one fold.

    Parameters
    ----------
    triu_vecs : ndarray, shape (n_cond, n_pairs_full, n_time, n_subs_total)
    pair_idx  : ndarray, indices selecting the held-out test-stimulus pairs
    pool_part_idx : ndarray, global participant indices in the sampled pool, shape (N,)
    test_part_local_idx : ndarray, indices *within the pool* designating held-out participants

    Returns
    -------
    upper_tc_fold : ndarray, shape (n_cond, n_time)
    lower_tc_fold : ndarray, shape (n_cond, n_time)
    """
    pool_vecs = triu_vecs[:, pair_idx, :, :][:, :, :, pool_part_idx]
    test_vecs = pool_vecs[:, :, :, test_part_local_idx]

    train_mask = np.ones(pool_vecs.shape[3], dtype=bool)
    train_mask[test_part_local_idx] = False
    train_vecs = pool_vecs[:, :, :, train_mask]

    mean_all = np.nanmean(pool_vecs, axis=3, keepdims=True)
    mean_train = np.nanmean(train_vecs, axis=3, keepdims=True)

    upper_pp = corr_over_pairs(mean_all, test_vecs)
    lower_pp = corr_over_pairs(mean_train, test_vecs)

    upper_tc_fold = np.nanmean(upper_pp, axis=2)
    lower_tc_fold = np.nanmean(lower_pp, axis=2)
    return upper_tc_fold, lower_tc_fold


# -----------------------------------------------------------------------------
# Main convergence analysis
# -----------------------------------------------------------------------------


def run_convergence(cfg: Config) -> str:
    rng = np.random.default_rng(cfg.random_seed)

    print(f"Loading EEG data from: {cfg.data_file}")
    all_data = np.load(cfg.data_file, mmap_mode="r")
    n_cond, n_stim_total, _, n_time_total, n_subs_total = all_data.shape
    print(f"Data shape: {all_data.shape}")

    if len(cfg.condition_names) != n_cond:
        raise ValueError(
            f"Expected {n_cond} condition names, got {len(cfg.condition_names)}"
        )

    time_indices, time_ms, auc_dx = validate_config(
        cfg, n_subs_total=n_subs_total, n_time_total=n_time_total
    )
    subsample_sizes = np.asarray(cfg.subsample_sizes, dtype=int)

    print("\nUsing manuscript-matched analysis window:")
    print(
        f"  {cfg.analysis_start_ms:.1f} to {cfg.analysis_stop_ms:.1f} ms, "
        f"{len(time_indices)} samples, indices {time_indices[0]}:{time_indices[-1] + 1}"
    )
    print(f"  First selected time point: {time_ms[0]:.4f} ms")
    print(f"  Last selected time point:  {time_ms[-1]:.4f} ms")
    print(f"  AUC dx: {auc_dx:.8f} ({'seconds' if auc_dx < 1 else 'custom/sample units'})")

    print(
        "\nPrecomputing upper-triangle distance vectors. "
        f"Metric = {cfg.metric!r}."
    )
    if cfg.metric == "correlation":
        print(
            "This matches the original analysis script (1 - np.corrcoef). "
            "It does NOT match the manuscript prose if that says cosine distance."
        )
    else:
        print(
            "This matches the manuscript prose if it says cosine distance. "
            "It does NOT match the original analysis script if that used 1 - np.corrcoef."
        )

    triu_vecs, pair_r, pair_c = precompute_triu_vectors(
        all_data,
        metric=cfg.metric,
        cache_file=cfg.triu_cache_file,
    )
    del all_data

    n_sizes = len(subsample_sizes)
    n_time_used = len(time_indices)

    upper_auc = np.full((n_sizes, n_cond, cfg.num_repeats), np.nan, dtype=np.float32)
    lower_auc = np.full((n_sizes, n_cond, cfg.num_repeats), np.nan, dtype=np.float32)
    upper_tc = np.full((n_sizes, n_cond, n_time_used, cfg.num_repeats), np.nan, dtype=np.float32)
    lower_tc = np.full((n_sizes, n_cond, n_time_used, cfg.num_repeats), np.nan, dtype=np.float32)

    global_participants = np.arange(n_subs_total)
    global_stimuli = np.arange(n_stim_total)

    for si, n_pool in enumerate(tqdm(subsample_sizes, desc="Convergence over total N")):
        for rep in range(cfg.num_repeats):
            upper_folds = np.full((n_cond, n_time_used, cfg.num_cv), np.nan, dtype=np.float32)
            lower_folds = np.full((n_cond, n_time_used, cfg.num_cv), np.nan, dtype=np.float32)

            for cv in range(cfg.num_cv):
                pool_part_idx = np.sort(rng.choice(global_participants, size=n_pool, replace=False))
                test_local = np.sort(rng.choice(np.arange(n_pool), size=cfg.num_test_part, replace=False))
                test_stim = np.sort(rng.choice(global_stimuli, size=cfg.num_test_stim, replace=False))
                pair_idx = stimulus_pair_index(test_stim, pair_r=pair_r, pair_c=pair_c)

                up_fold, low_fold = compute_fold_bounds(
                    triu_vecs=triu_vecs,
                    pair_idx=pair_idx,
                    pool_part_idx=pool_part_idx,
                    test_part_local_idx=test_local,
                )

                upper_folds[:, :, cv] = up_fold[:, time_indices]
                lower_folds[:, :, cv] = low_fold[:, time_indices]

            mean_upper_tc = np.nanmean(upper_folds, axis=2)
            mean_lower_tc = np.nanmean(lower_folds, axis=2)

            upper_tc[si, :, :, rep] = mean_upper_tc
            lower_tc[si, :, :, rep] = mean_lower_tc

            upper_auc[si, :, rep] = np.trapz(mean_upper_tc, dx=auc_dx, axis=1)
            lower_auc[si, :, rep] = np.trapz(mean_lower_tc, dx=auc_dx, axis=1)

    np.savez(
        cfg.output_file,
        subsample_sizes=subsample_sizes,
        upper_auc=upper_auc,
        lower_auc=lower_auc,
        upper_timecourse=upper_tc,
        lower_timecourse=lower_tc,
        condition_names=np.array(cfg.condition_names, dtype=object),
        time_indices=time_indices,
        time_ms=time_ms,
        metric=np.array(cfg.metric, dtype=object),
        num_cv=np.array(cfg.num_cv),
        num_repeats=np.array(cfg.num_repeats),
        num_test_part=np.array(cfg.num_test_part),
        num_test_stim=np.array(cfg.num_test_stim),
        auc_dx=np.array(auc_dx),
        sampling_rate_hz=np.array(cfg.sampling_rate_hz),
        analysis_start_ms=np.array(cfg.analysis_start_ms),
        analysis_stop_ms=np.array(cfg.analysis_stop_ms),
        random_seed=np.array(cfg.random_seed),
    )

    print_summary(
        upper_auc=upper_auc,
        lower_auc=lower_auc,
        subsample_sizes=subsample_sizes,
        condition_names=cfg.condition_names,
    )

    if cfg.save_plots:
        plot_convergence(
            output_file=cfg.output_file,
            full_n=n_subs_total,
            prefix=cfg.plot_prefix,
        )

    print(f"\nSaved results to: {cfg.output_file}")
    return cfg.output_file


# -----------------------------------------------------------------------------
# Reporting / plotting
# -----------------------------------------------------------------------------


def print_summary(
    upper_auc: np.ndarray,
    lower_auc: np.ndarray,
    subsample_sizes: np.ndarray,
    condition_names: Iterable[str],
) -> None:
    condition_names = list(condition_names)

    print("\n=== Upper noise ceiling AUC (mean ± SD across repeats) ===")
    for si, n_pool in enumerate(subsample_sizes):
        print(f"\nTotal participant pool N = {n_pool}")
        for ci, name in enumerate(condition_names):
            vals = upper_auc[si, ci]
            print(f"  {name:22s}: {np.nanmean(vals):.4f} ± {np.nanstd(vals):.4f}")

    print("\n=== Lower noise ceiling AUC (mean ± SD across repeats) ===")
    for si, n_pool in enumerate(subsample_sizes):
        print(f"\nTotal participant pool N = {n_pool}")
        for ci, name in enumerate(condition_names):
            vals = lower_auc[si, ci]
            print(f"  {name:22s}: {np.nanmean(vals):.4f} ± {np.nanstd(vals):.4f}")

    full_idx = int(np.argmax(subsample_sizes))
    full_rank_upper = tuple(np.argsort(np.nanmean(upper_auc[full_idx], axis=1))[::-1])
    full_rank_lower = tuple(np.argsort(np.nanmean(lower_auc[full_idx], axis=1))[::-1])

    print("\n=== Rank-order stability relative to the largest N ===")
    print(f"Reference upper-rank order: {[condition_names[i] for i in full_rank_upper]}")
    print(f"Reference lower-rank order: {[condition_names[i] for i in full_rank_lower]}")
    for si, n_pool in enumerate(subsample_sizes):
        upper_match = np.mean([
            tuple(np.argsort(upper_auc[si, :, rep])[::-1]) == full_rank_upper
            for rep in range(upper_auc.shape[2])
        ])
        lower_match = np.mean([
            tuple(np.argsort(lower_auc[si, :, rep])[::-1]) == full_rank_lower
            for rep in range(lower_auc.shape[2])
        ])
        print(
            f"  N={n_pool:>3d} | upper match={upper_match:.2f} | lower match={lower_match:.2f}"
        )



def _mean_and_ci(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(arr, axis=2)
    lo = np.nanpercentile(arr, 2.5, axis=2)
    hi = np.nanpercentile(arr, 97.5, axis=2)
    return mean, lo, hi



def plot_convergence(output_file: str, full_n: int, prefix: str) -> None:
    res = np.load(output_file, allow_pickle=True)
    subsample_sizes = res["subsample_sizes"]
    upper_auc = res["upper_auc"]
    lower_auc = res["lower_auc"]
    condition_names = [str(x) for x in res["condition_names"]]
    condition_colors = {
        "Original": "#980000",
        "Texture-synthesized": "#0b5394",
        "Object-only": "#339966",
    }

    upper_mean, upper_lo, upper_hi = _mean_and_ci(upper_auc)
    lower_mean, lower_lo, lower_hi = _mean_and_ci(lower_auc)

    plt.figure(figsize=(7.0, 4.5))
    for ci, name in enumerate(condition_names):
        plt.plot(subsample_sizes, upper_mean[:, ci], marker="o", label=name, color=color)
        plt.fill_between(subsample_sizes, upper_lo[:, ci], upper_hi[:, ci], alpha=0.2)
    plt.axvline(full_n, linestyle="--", linewidth=1)
    plt.xlabel("Total available participants (N)")
    plt.ylabel("Upper noise-ceiling AUC")
    plt.title("Upper noise-ceiling convergence")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{prefix}_upper_auc.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7.0, 4.5))
    for ci, name in enumerate(condition_names):
        plt.plot(subsample_sizes, lower_mean[:, ci], marker="o", label=name,color=color)
        plt.fill_between(subsample_sizes, lower_lo[:, ci], lower_hi[:, ci], alpha=0.2,color=color)
    plt.axvline(full_n, linestyle="--", linewidth=1)
    plt.xlabel("Total available participants (N)")
    plt.ylabel("Lower noise-ceiling AUC")
    plt.title("Lower noise-ceiling convergence")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{prefix}_lower_auc.png", dpi=300, bbox_inches="tight")
    plt.close()

    full_idx = int(np.argmax(subsample_sizes))
    full_rank_upper = tuple(np.argsort(np.nanmean(upper_auc[full_idx], axis=1))[::-1])

    rank_match_upper = []
    for si in range(len(subsample_sizes)):
        rank_match_upper.append(np.mean([
            tuple(np.argsort(upper_auc[si, :, rep])[::-1]) == full_rank_upper
            for rep in range(upper_auc.shape[2])
        ]))

    plt.figure(figsize=(7.0, 4.0))
    plt.plot(subsample_sizes, rank_match_upper, marker="o",color=color)
    plt.axvline(full_n, linestyle="--", linewidth=1)
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("Total available participants (N)")
    plt.ylabel("P(full-sample upper rank order)")
    plt.title("Rank-order stability")
    plt.tight_layout()
    plt.savefig(f"{prefix}_rank_stability.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plots: {prefix}_upper_auc.png, {prefix}_lower_auc.png, {prefix}_rank_stability.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compute the archived matched cross-validation noise ceiling.')
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    target = root / "derivatives" / "noise_ceiling"
    target.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_file=str(root / "preprocessed_eeg/eeg_occipital_trialaveraged.npy"),
                 output_file=str(target / CONFIG.output_file),
                 triu_cache_file=str(target / CONFIG.triu_cache_file),
                 plot_prefix=str(target / CONFIG.plot_prefix))
    run_convergence(cfg)
