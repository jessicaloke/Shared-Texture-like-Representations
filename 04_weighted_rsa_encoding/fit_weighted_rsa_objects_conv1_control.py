import argparse
from pathlib import Path
import json
import os
import pickle
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV
from tqdm import tqdm


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
CACHE_DTYPE = np.float32
RIDGE_ALPHAS = np.logspace(-1, 5, 7)
MODEL_ORDER = ['alexnet', 'resnet18', 'resnet50', 'vgg16', 'vit_b_16']
# FEATURE_SUFFIX = 'objects_conv_1_1000'
FEATURE_SUFFIX = 'conv_1'
FEATURE_LABEL = 'texturized-object-only'


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def load_pickle(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_json(path: str, payload: dict) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def gen_test_stim(total_stim: int, num_test_stim: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(total_stim, num_test_stim, replace=False))


def build_pair_index_map(n_stim: int) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Returns:
        full_triu: tuple of row/col indices for the upper triangle of an n_stim x n_stim matrix
        pair_map: matrix where pair_map[i, j] gives the position of (i, j) in the flattened
                  upper-triangle vector for i < j. Entries on/below diagonal are -1.
    """
    full_triu = np.triu_indices(n_stim, k=1)
    pair_map = np.full((n_stim, n_stim), -1, dtype=np.int32)
    pair_map[full_triu] = np.arange(full_triu[0].size, dtype=np.int32)
    return full_triu, pair_map


def subset_pair_indices(subset: np.ndarray, pair_map: np.ndarray) -> np.ndarray:
    """
    Map a subset of stimulus indices to the corresponding positions in the
    flattened full upper triangle.
    """
    subset = np.asarray(subset)
    local_map = pair_map[np.ix_(subset, subset)]
    local_triu = np.triu_indices(subset.size, k=1)
    return local_map[local_triu]


def standardize_columns(X: np.ndarray) -> np.ndarray:
    """
    Standardize each column independently.
    """
    X = np.asarray(X, dtype=np.float64)
    mu = np.nanmean(X, axis=0, keepdims=True)
    sigma = np.nanstd(X, axis=0, keepdims=True)
    sigma[sigma == 0] = 1.0
    return (X - mu) / sigma


def corr_cols_broadcast(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Columnwise Pearson correlation along axis=0 with broadcasting.

    a: (n_samples, n_time, n_targets)
    b: (n_samples, n_time, n_targets) or (n_samples, n_time, 1)
    returns: (n_time, n_targets)
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    a_centered = a - np.nanmean(a, axis=0, keepdims=True)
    b_centered = b - np.nanmean(b, axis=0, keepdims=True)

    num = np.nansum(a_centered * b_centered, axis=0)
    den = np.sqrt(np.nansum(a_centered ** 2, axis=0) * np.nansum(b_centered ** 2, axis=0))

    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def r2_cols_broadcast(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Columnwise R^2 along axis=0 with broadcasting.

    y_true: (n_samples, n_time, n_targets)
    y_pred: (n_samples, n_time, n_targets) or (n_samples, n_time, 1)
    returns: (n_time, n_targets)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ss_res = np.nansum((y_true - y_pred) ** 2, axis=0)
    y_mean = np.nanmean(y_true, axis=0, keepdims=True)
    ss_tot = np.nansum((y_true - y_mean) ** 2, axis=0)

    out = np.full_like(ss_res, np.nan, dtype=np.float64)
    np.divide(ss_res, ss_tot, out=out, where=ss_tot > 0)
    return 1.0 - out


def model_sort_key(item: Tuple[str, int]) -> Tuple[int, str, int]:
    model, seed = item
    try:
        model_idx = MODEL_ORDER.index(model)
    except ValueError:
        model_idx = len(MODEL_ORDER)
    return model_idx, model, seed


def discover_feature_files(
    feature_dir: str,
    feature_suffix: str = FEATURE_SUFFIX,
    models_filter: Optional[List[str]] = None,
    seeds_filter: Optional[List[int]] = None,
) -> List[Tuple[str, int, str]]:
    """
    Finds files like:
        feats_alexnet_seed_7_objects_conv_1_1000
    and returns a sorted list of (model, seed, full_path).
    """
    pattern = re.compile(rf'^feats_(.+?)_seed_(\d+)_{re.escape(feature_suffix)}(?:\.pkl)?$')

    found: List[Tuple[str, int, str]] = []
    for name in os.listdir(feature_dir):
        match = pattern.match(name)
        if match is None:
            continue

        model = match.group(1)
        seed = int(match.group(2))

        if models_filter is not None and model not in models_filter:
            continue
        if seeds_filter is not None and seed not in seeds_filter:
            continue

        found.append((model, seed, os.path.join(feature_dir, name)))

    found.sort(key=lambda x: model_sort_key((x[0], x[1])))
    return found


# -----------------------------------------------------------------------------
# Precomputation
# -----------------------------------------------------------------------------
def precompute_feature_pair_vectors(
    feats: Dict[str, np.ndarray],
    full_triu: Tuple[np.ndarray, np.ndarray],
    dtype=CACHE_DTYPE,
) -> np.ndarray:
    """
    Convert a layer dict into a [n_full_pairs, n_layers] matrix of flattened RDM vectors.
    This is computed once per model/seed/feature-set and later sliced for train/test splits.
    """
    layers = []
    for i, v in enumerate(feats.values()):
        v = np.asarray(v)
        if v.ndim > 2:
            v = v.reshape(v.shape[0], -1)

        if np.isnan(v).any():
            print(f'NaN found in feature layer_{i}')
            layer_vec = np.full(full_triu[0].size, np.nan, dtype=np.float64)
        else:
            rdm = 1.0 - np.corrcoef(v)
            layer_vec = rdm[full_triu]

        layers.append(layer_vec.astype(dtype, copy=False))

    return np.column_stack(layers)


def precompute_eeg_pair_vectors(
    all_data: np.ndarray,
    full_triu: Tuple[np.ndarray, np.ndarray],
    dtype=CACHE_DTYPE,
) -> np.ndarray:
    """
    Build flattened EEG RDM vectors once for all stimuli, conditions, times, and subjects.

    Output shape: [n_cond, n_full_pairs, n_time, n_subs]
    """
    n_cond, _, _, n_time, n_subs = all_data.shape
    n_pairs = full_triu[0].size
    out = np.empty((n_cond, n_pairs, n_time, n_subs), dtype=dtype)

    for c in tqdm(range(n_cond), desc='Precomputing EEG RDM vectors'):
        for pp in range(n_subs):
            for t in range(n_time):
                x = all_data[c, :, :, t, pp]
                if np.isnan(x).any():
                    out[c, :, t, pp] = np.nan
                else:
                    rdm = 1.0 - np.corrcoef(x)
                    if np.isnan(rdm).any():
                        print(f'NaN found in EEG RDMs: condition={c}, participant={pp}, time={t}')
                        out[c, :, t, pp] = np.nan
                    else:
                        out[c, :, t, pp] = rdm[full_triu].astype(dtype, copy=False)
    return out


# -----------------------------------------------------------------------------
# Model fitting / evaluation
# -----------------------------------------------------------------------------
def fit_ridge_mean_betas(Y_train: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """
    Y_train: [n_pairs, n_time, n_train_parts]
    X_train: [n_pairs, n_features]

    Returns:
        mean betas across training participants, shape [n_time, n_features]
    """
    n_pairs, n_time, n_train_parts = Y_train.shape
    Y2 = Y_train.reshape(n_pairs, n_time * n_train_parts)
    Y2 = standardize_columns(Y2)

    try:
        model = RidgeCV(
            alphas=RIDGE_ALPHAS,
            scoring='explained_variance',
            alpha_per_target=True,
        )
        model.fit(X_train, Y2)
        coef = model.coef_
    except TypeError:
        coef = np.empty((Y2.shape[1], X_train.shape[1]), dtype=np.float64)
        for j in range(Y2.shape[1]):
            m = RidgeCV(alphas=RIDGE_ALPHAS, scoring='explained_variance')
            m.fit(X_train, Y2[:, j])
            coef[j] = m.coef_

    coef = coef.reshape(n_time, n_train_parts, X_train.shape[1])
    return np.nanmean(coef, axis=1)


def calc_bounds_from_vectors(
    Y_test_all: np.ndarray,
    train_parts: np.ndarray,
    test_parts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Y_test_all: [n_pairs, n_time, n_subs]
    Returns:
        upper_bound: [n_time, n_test_parts]
        lower_bound: [n_time, n_test_parts]
    """
    Y_test = Y_test_all[:, :, test_parts]
    mean_all = np.nanmean(Y_test_all, axis=2, keepdims=True)
    mean_train = np.nanmean(Y_test_all[:, :, train_parts], axis=2, keepdims=True)

    upper = corr_cols_broadcast(Y_test, mean_all)
    lower = corr_cols_broadcast(Y_test, mean_train)
    return upper, lower


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Model only the texturized-object-only feature condition (obj_conv1).'
    )
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument(
        '--feature-dir',
        default=None,
        help='Directory containing obj_conv1 feature files.',
    )
    parser.add_argument(
        '--eeg-path',
        default=None,
        help='Trial-averaged EEG NPY or original EEG pickle.',
    )
    parser.add_argument(
        '--save-root',
        default=None,
        help='Root directory for new obj_conv1 results.',
    )
    parser.add_argument('--num-test-stim', type=int, default=100)
    parser.add_argument('--num-test-part', type=int, default=15)
    parser.add_argument('--num-cv', type=int, default=50)
    parser.add_argument(
        '--cv-seed',
        type=int,
        default=0,
        help='Random seed for CV split generation. Set to a different int for a new split schedule.',
    )
    parser.add_argument(
        '--models',
        nargs='*',
        default=None,
        help='Optional subset of models to run.',
    )
    parser.add_argument(
        '--seeds',
        nargs='*',
        type=int,
        default=None,
        help='Optional subset of feature extraction seeds to run.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_dir.expanduser().resolve()
    args.feature_dir = args.feature_dir or str(root / "derivatives/model_feats/obj_conv_1")
    args.eeg_path = args.eeg_path or str(root / "preprocessed_eeg/eeg_occipital_trialaveraged.npy")
    args.save_root = args.save_root or str(root / "derivatives/model_fits_obj_conv1")

    if not os.path.isdir(args.feature_dir):
        raise FileNotFoundError(f'Feature directory not found: {args.feature_dir}')
    if not os.path.exists(args.eeg_path):
        raise FileNotFoundError(
            f'EEG file not found: {args.eeg_path}. Pass --eeg-path with the correct location.'
        )

    discovered = discover_feature_files(
        feature_dir=args.feature_dir,
        models_filter=args.models,
        seeds_filter=args.seeds,
    )
    if not discovered:
        raise RuntimeError(
            'No obj_conv1 feature files were found. Expected names like '
            f'feats_<model>_seed_<seed>_{FEATURE_SUFFIX}'
        )

    print('Found obj_conv1 feature files for:')
    for model, seed, path in discovered:
        print(f'  - model={model:10s} seed={seed:<3d} path={path}')

    rng = np.random.default_rng(args.cv_seed)

    all_data = np.load(args.eeg_path, mmap_mode="r") if args.eeg_path.endswith(".npy") else load_pickle(args.eeg_path)
    num_conds, num_stim, _, num_time, num_subs = all_data.shape
    full_triu, pair_map = build_pair_index_map(num_stim)

    eeg_full = precompute_eeg_pair_vectors(all_data, full_triu, dtype=CACHE_DTYPE)

    all_stim = np.arange(num_stim)
    all_parts = np.arange(num_subs)

    for model, seed, feat_path in discovered:
        print(f'\nRunning model={model}, seed={seed} ({FEATURE_LABEL})')
        feats_obj_conv1 = load_pickle(feat_path)
        obj_conv1_full = precompute_feature_pair_vectors(feats_obj_conv1, full_triu, dtype=CACHE_DTYPE)

        all_corr_vals = np.full(
            (num_conds, num_time, args.num_test_part, args.num_cv), np.nan, dtype=np.float64
        )
        all_r2_vals = np.full(
            (num_conds, num_time, args.num_test_part, args.num_cv), np.nan, dtype=np.float64
        )
        all_bounds = np.full(
            (2, num_conds, num_time, args.num_test_part, args.num_cv), np.nan, dtype=np.float64
        )

        for cv in tqdm(range(args.num_cv), desc=f'{model}-seed{seed}'):
            test_stim = gen_test_stim(num_stim, args.num_test_stim, rng)
            train_stim = np.setdiff1d(all_stim, test_stim, assume_unique=True)

            test_parts = np.sort(rng.choice(num_subs, args.num_test_part, replace=False))
            train_parts = np.setdiff1d(all_parts, test_parts, assume_unique=True)

            train_pair_idx = subset_pair_indices(train_stim, pair_map)
            test_pair_idx = subset_pair_indices(test_stim, pair_map)

            X_train = standardize_columns(obj_conv1_full[train_pair_idx])
            X_test = standardize_columns(obj_conv1_full[test_pair_idx])

            for c in range(num_conds):
                Y_train = eeg_full[c, train_pair_idx][:, :, train_parts]
                betas = fit_ridge_mean_betas(Y_train, X_train)

                Y_test_all = eeg_full[c, test_pair_idx]
                Y_test = Y_test_all[:, :, test_parts]
                Y_test_std = standardize_columns(Y_test.reshape(Y_test.shape[0], -1)).reshape(
                    Y_test.shape[0], Y_test.shape[1], Y_test.shape[2]
                )

                pred = X_test @ betas.T

                all_r2_vals[c, :, :, cv] = r2_cols_broadcast(Y_test_std, pred[:, :, None])
                all_corr_vals[c, :, :, cv] = corr_cols_broadcast(Y_test_std, pred[:, :, None])

                upper, lower = calc_bounds_from_vectors(Y_test_all, train_parts, test_parts)
                all_bounds[0, c, :, :, cv] = upper
                all_bounds[1, c, :, :, cv] = lower

        save_dir = os.path.join(args.save_root, model, f'seed_number-{seed}')
        os.makedirs(save_dir, exist_ok=True)

        np.save(os.path.join(save_dir, 'r2_vals.npy'), all_r2_vals)
        np.save(os.path.join(save_dir, 'corr_vals.npy'), all_corr_vals)
        np.save(os.path.join(save_dir, 'bounds.npy'), all_bounds)
        save_json(
            os.path.join(save_dir, 'metadata.json'),
            {
                'feature_condition': FEATURE_LABEL,
                'feature_suffix': FEATURE_SUFFIX,
                'feature_file': feat_path,
                'feature_dir': args.feature_dir,
                'eeg_path': args.eeg_path,
                'model': model,
                'seed': seed,
                'num_conditions': int(num_conds),
                'num_stimuli': int(num_stim),
                'num_timepoints': int(num_time),
                'num_subjects': int(num_subs),
                'num_test_stim': int(args.num_test_stim),
                'num_test_part': int(args.num_test_part),
                'num_cv': int(args.num_cv),
                'cv_seed': int(args.cv_seed),
                'saved_arrays': {
                    'corr_vals': 'corr_vals.npy',
                    'r2_vals': 'r2_vals.npy',
                    'bounds': 'bounds.npy',
                },
            },
        )
        print(f'Results saved to: {save_dir}')


if __name__ == '__main__':
    main()
