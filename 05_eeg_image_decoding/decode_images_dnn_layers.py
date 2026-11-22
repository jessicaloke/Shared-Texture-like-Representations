#!/usr/bin/env python3
"""
Resumable decoder for category labels from saved DNN feature pickles.

This is a drop-in replacement for your previous script with these additions:
- one checkpoint CSV per model x condition x layer;
- automatic skip of complete, matching checkpoints on restart;
- atomic writes for checkpoints, final CSVs, and layer-cache .npy files;
- validation that checkpoints match the current labels, source feature files, CV
  settings, classifier settings, and selected seeds;
- cache reuse for complete .npy layer files, with stale-cache detection based on
  source pickle mtimes;
- optional memory-safe feature transforms for huge early CNN layers, especially VGG.

Example:
python decode_images_dnn_layers.py \
  --feature-root model_feats/ \
  --conditions conv_1 obj original \
  --reference-condition original \
  --cv-mode stratified_shuffle \
  --test-size 0.2 \
  --n-splits 10 \
  --seed-policy intersection \
  --expected-n-classes 200 \
  --outdir derivatives/decoding/dnn_stratified

For VGG or any model with very large early convolutional activations, use for example:
python decode_images_dnn_layers.py \
  --feature-root model_feats/ \
  --conditions conv_1 obj original \
  --reference-condition original \
  --cv-mode stratified_shuffle \
  --test-size 0.2 \
  --n-splits 10 \
  --seed-policy intersection \
  --expected-n-classes 200 \
  --outdir derivatives/decoding/dnn_stratified \
  --models vgg16 \
  --feature-transform auto_reduce \
  --pool-grid 1 \
  --force-cache \
  --force-decode
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


FEATURE_RE = re.compile(r"^feats_(?P<model>.+)_seed_(?P<seed>\d+)_(?P<tag>.+)$")
CHECKPOINT_VERSION = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    p.add_argument("--feature-root", type=str, default=None,
                   help="Root directory containing condition folders such as conv_1/, obj/, original/.")
    p.add_argument("--conditions", nargs="+", default=["conv_1", "obj", "original"],
                   help="Condition folder names under --feature-root.")
    p.add_argument("--reference-condition", type=str, default="original",
                   help="Reference condition used for condition-minus-reference deltas.")
    p.add_argument("--models", nargs="+", default=None,
                   help="Models to decode. Default: intersection across requested conditions.")
    p.add_argument("--outdir", type=str, default=None,
                   help=("Output directory for durable decoding outputs: checkpoints, CSVs, and plots. "
                         "Use persistent storage here, not /mnt/sagemaker-nvme, if you want results to survive restarts."))
    p.add_argument("--cache-root", type=str, default=None,
                   help=("Optional directory for the per-layer .npy cache. Use this to keep large scratch files "
                         "on fast ephemeral storage such as /mnt/sagemaker-nvme while keeping --outdir persistent. "
                         "Default: <outdir>/<cache_subdir>."))
    p.add_argument("--s3-out", type=str, default=None,
                   help=("Optional S3 URI, e.g. s3://my-bucket/path, to sync durable outputs to. "
                         "The layer cache is excluded from sync."))
    p.add_argument("--sync-every-checkpoint", action="store_true",
                   help=("When --s3-out is set, sync durable outputs to S3 after every completed layer. "
                         "This is safest on preemptible/unstable sessions, but slower than final-only sync."))
    p.add_argument("--cv-mode", choices=["leave_one_seed_out", "stratified_shuffle"],
                   default="leave_one_seed_out",
                   help="Cross-validation scheme.")
    p.add_argument("--seed-policy", choices=["intersection", "per_condition"], default="intersection",
                   help=("Use shared seeds across conditions for fair paired condition comparisons "
                         "or use all seeds available per condition."))
    p.add_argument("--n-splits", type=int, default=50,
                   help="Number of splits when --cv-mode stratified_shuffle.")
    p.add_argument("--test-size", type=float, default=0.3,
                   help="Test fraction when --cv-mode stratified_shuffle.")
    p.add_argument("--classifier", choices=["linear_svc", "rbf_svc"], default="linear_svc",
                   help="Decoder type. linear_svc is much faster for high-dimensional layers.")
    p.add_argument("--C", type=float, default=1.0,
                   help="SVM regularization strength.")
    p.add_argument("--svd-threshold", type=int, default=4096,
                   help="Apply TruncatedSVD only when n_features exceeds this threshold.")
    p.add_argument("--svd-components", type=int, default=256,
                   help="Max components for TruncatedSVD. Set to 0 to disable.")
    p.add_argument("--labels-csv", type=str, default=None,
                   help=("Optional CSV with one row per feature row and a category label column. "
                         "Required if n_stimulus rows is not exactly --expected-n-classes."))
    p.add_argument("--label-col", type=str, default=None,
                   help="Column name in --labels-csv. Default: category, label, or the only column.")
    p.add_argument("--expected-n-classes", type=int, default=200,
                   help="Expected number of categories. Set to 0 to disable this check.")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--force-cache", action="store_true",
                   help="Rebuild the per-layer cache even if cached .npy files already exist.")
    p.add_argument("--force-decode", action="store_true",
                   help="Recompute per-layer decoding checkpoints even if valid checkpoints already exist.")
    p.add_argument("--feature-transform",
                   choices=["flatten", "global_avg_pool", "adaptive_avg_pool", "global_mean_std_pool", "random_subset", "auto_reduce"],
                   default="flatten",
                   help=("How to reduce feature arrays before caching/decoding. "
                         "flatten preserves the original behavior. "
                         "global_avg_pool/adaptive_avg_pool pool spatial/token dimensions. "
                         "random_subset keeps a deterministic subset of flattened features. "
                         "auto_reduce pools arrays with ndim>=3 and subsets very wide 2D arrays."))
    p.add_argument("--pool-grid", type=int, default=1,
                   help=("Grid size for --feature-transform adaptive_avg_pool or auto_reduce on spatial arrays. "
                         "1 is global average pooling; 2 gives a 2x2 spatial grid for 4D arrays."))
    p.add_argument("--channel-axis", choices=["auto", "first", "last"], default="auto",
                   help=("Channel/feature axis for pooling. For PyTorch CNNs such as VGG, auto usually resolves to first. "
                         "Use first for N,C,H,W and last for N,H,W,C or N,tokens,C."))
    p.add_argument("--max-features", type=int, default=65536,
                   help=("Maximum features kept by random_subset and by auto_reduce for very wide 2D arrays. "
                         "Set <=0 to disable feature subsetting."))
    p.add_argument("--feature-subset-seed", type=int, default=12345,
                   help="Seed used to choose deterministic feature subsets when subsetting is active.")
    p.add_argument("--max-decode-array-gb", type=float, default=12.0,
                   help=("Safety guard: fail before loading a layer if cached arrays across seeds exceed this many GB. "
                         "Set 0 to disable. This prevents OS-level OOM kills on huge flattened VGG layers."))
    p.add_argument("--finite-check", choices=["all", "sample", "none"], default="sample",
                   help="How aggressively to check cached arrays for NaN/Inf before fitting.")
    args = p.parse_args()
    root = args.project_dir.expanduser().resolve()
    args.feature_root = args.feature_root or str(root / "derivatives/model_feats")
    args.outdir = args.outdir or str(root / "derivatives/decoding/dnn_all_layers")
    args.project_dir = str(root)
    return args


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass




def sync_outputs_to_s3(outdir: Path, s3_out: str | None, *, reason: str) -> None:
    """Sync durable outputs to S3, excluding large layer caches and temporary files."""
    if not s3_out:
        return
    if not s3_out.startswith("s3://"):
        raise ValueError(f"--s3-out must start with s3://, got: {s3_out}")
    cmd = [
        "aws", "s3", "sync", str(outdir), s3_out.rstrip("/"),
        "--only-show-errors",
        "--exclude", "layer_cache*/**",
        "--exclude", ".*.tmp.*",
        "--exclude", "*.tmp.*",
    ]
    print(f"[sync] {reason}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def flatten_if_needed(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Feature array is scalar; expected shape (n_stimuli, ...).")
    if arr.ndim == 1:
        arr = arr.reshape(arr.shape[0], 1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float32, copy=False)


def _split_edges(length: int, n_bins: int) -> List[Tuple[int, int]]:
    if length <= 0:
        raise ValueError("Cannot pool an empty spatial/token dimension.")
    n_bins = max(1, min(int(n_bins), int(length)))
    edges = np.linspace(0, length, n_bins + 1)
    edges = np.rint(edges).astype(int)
    edges[0] = 0
    edges[-1] = length

    out: List[Tuple[int, int]] = []
    for i in range(n_bins):
        start = int(edges[i])
        stop = int(edges[i + 1])
        if stop <= start:
            stop = min(length, start + 1)
        out.append((start, stop))
    return out


def resolve_channel_axis(arr: np.ndarray, channel_axis: str) -> int:
    """Return the absolute channel axis for an array with batch axis 0."""
    if arr.ndim < 3:
        raise ValueError("Channel axis is only meaningful for arrays with ndim >= 3.")

    if channel_axis == "first":
        return 1
    if channel_axis == "last":
        return arr.ndim - 1
    if channel_axis != "auto":
        raise ValueError(f"Unknown channel_axis={channel_axis!r}")

    # Common image cases:
    #   PyTorch CNN:      N, C, H, W
    #   TensorFlow/Keras: N, H, W, C
    if arr.ndim == 4:
        d1, d2, d3 = arr.shape[1], arr.shape[2], arr.shape[3]
        if d2 == d3 and d1 != d2:
            return 1       # N,C,H,W
        if d1 == d2 and d3 != d1:
            return 3       # N,H,W,C
        # Ambiguous fallback: prefer the edge dimension that looks less spatial.
        return 1 if d1 >= d3 else 3

    # Common transformer case is N,tokens,channels, so last is the safer auto fallback.
    if arr.ndim == 3:
        return 2

    # For higher-dimensional tensors, assume channel-first after batch.
    return 1


def _pool_3d(arr: np.ndarray, *, grid: int, channel_axis: str, include_std: bool) -> np.ndarray:
    c_axis = resolve_channel_axis(arr, channel_axis)
    if c_axis != 1:
        arr = np.moveaxis(arr, c_axis, 1)
    # Now N,C,L.
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D after moveaxis, got shape {arr.shape}")

    _, _, length = arr.shape
    pieces = []
    for start, stop in _split_edges(length, grid):
        region = arr[:, :, start:stop]
        pieces.append(region.mean(axis=2))
        if include_std:
            pieces.append(region.std(axis=2))
    return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)


def _pool_4d(arr: np.ndarray, *, grid: int, channel_axis: str, include_std: bool) -> np.ndarray:
    c_axis = resolve_channel_axis(arr, channel_axis)
    if c_axis != 1:
        arr = np.moveaxis(arr, c_axis, 1)
    # Now N,C,H,W.
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D after moveaxis, got shape {arr.shape}")

    _, _, height, width = arr.shape
    h_edges = _split_edges(height, grid)
    w_edges = _split_edges(width, grid)

    pieces = []
    for h0, h1 in h_edges:
        for w0, w1 in w_edges:
            region = arr[:, :, h0:h1, w0:w1]
            pieces.append(region.mean(axis=(2, 3)))
            if include_std:
                pieces.append(region.std(axis=(2, 3)))
    return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)


def _pool_nd(arr: np.ndarray, *, channel_axis: str, include_std: bool) -> np.ndarray:
    c_axis = resolve_channel_axis(arr, channel_axis)
    if c_axis != 1:
        arr = np.moveaxis(arr, c_axis, 1)
    reduce_axes = tuple(range(2, arr.ndim))
    pieces = [arr.mean(axis=reduce_axes)]
    if include_std:
        pieces.append(arr.std(axis=reduce_axes))
    return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)


def deterministic_feature_indices(
    n_features: int,
    max_features: int,
    *,
    feature_key: str,
    feature_subset_seed: int,
) -> np.ndarray | None:
    if max_features <= 0 or n_features <= max_features:
        return None

    payload = f"{feature_subset_seed}:{feature_key}".encode("utf-8")
    seed = int(hashlib.sha256(payload).hexdigest()[:16], 16) % (2 ** 32)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_features, size=max_features, replace=False))


def subset_features_if_needed(
    X: np.ndarray,
    *,
    max_features: int,
    feature_key: str,
    feature_subset_seed: int,
) -> np.ndarray:
    idx = deterministic_feature_indices(
        X.shape[1],
        max_features,
        feature_key=feature_key,
        feature_subset_seed=feature_subset_seed,
    )
    if idx is None:
        return X.astype(np.float32, copy=False)
    return X[:, idx].astype(np.float32, copy=False)


def transform_feature_array(
    arr: np.ndarray,
    *,
    feature_transform: str,
    pool_grid: int,
    channel_axis: str,
    max_features: int,
    feature_subset_seed: int,
    feature_key: str,
) -> np.ndarray:
    """Convert one layer activation array to a 2D matrix safe for decoding.

    flatten preserves the original behavior. The pooling/subsetting modes are meant
    for early CNN layers such as VGG features.0, where flattening creates millions
    of features per image and can cause OS-level OOM kills during decoding.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Feature array is scalar; expected shape (n_stimuli, ...).")

    if feature_transform == "flatten":
        return flatten_if_needed(arr)

    if feature_transform not in {
        "global_avg_pool",
        "adaptive_avg_pool",
        "global_mean_std_pool",
        "random_subset",
        "auto_reduce",
    }:
        raise ValueError(f"Unknown feature_transform={feature_transform!r}")

    # Keep already-vector features as-is unless explicit/automatic subsetting is requested.
    if arr.ndim <= 2:
        X = flatten_if_needed(arr)
        if feature_transform == "random_subset" or feature_transform == "auto_reduce":
            X = subset_features_if_needed(
                X,
                max_features=max_features,
                feature_key=feature_key,
                feature_subset_seed=feature_subset_seed,
            )
        return X

    if feature_transform == "random_subset":
        X = flatten_if_needed(arr)
        return subset_features_if_needed(
            X,
            max_features=max_features,
            feature_key=feature_key,
            feature_subset_seed=feature_subset_seed,
        )

    include_std = feature_transform == "global_mean_std_pool"
    grid = 1 if feature_transform in {"global_avg_pool", "global_mean_std_pool"} else max(1, int(pool_grid))

    if arr.ndim == 3:
        X = _pool_3d(arr, grid=grid, channel_axis=channel_axis, include_std=include_std)
    elif arr.ndim == 4:
        X = _pool_4d(arr, grid=grid, channel_axis=channel_axis, include_std=include_std)
    else:
        X = _pool_nd(arr, channel_axis=channel_axis, include_std=include_std)

    # auto_reduce also protects against large pooled grids or unusual arrays.
    if feature_transform == "auto_reduce":
        X = subset_features_if_needed(
            X,
            max_features=max_features,
            feature_key=feature_key,
            feature_subset_seed=feature_subset_seed,
        )
    return X.astype(np.float32, copy=False)


def cache_subdir_name(args: argparse.Namespace) -> str:
    if args.feature_transform == "flatten":
        # Preserve the previous cache location for exact drop-in behavior.
        return "layer_cache"
    return (
        f"layer_cache__{safe_name(args.feature_transform)}"
        f"__grid_{int(args.pool_grid)}"
        f"__ch_{safe_name(args.channel_axis)}"
        f"__maxfeat_{int(args.max_features)}"
        f"__subseed_{int(args.feature_subset_seed)}"
    )


def cache_layer_file(cache_root: Path, model: str, condition: str, seed: int, layer_idx: int, layer_name: str) -> Path:
    layer_stub = f"layer_{layer_idx:03d}__{safe_name(layer_name)}.npy"
    return cache_root / safe_name(model) / condition / f"seed_{seed}" / layer_stub


def decode_checkpoint_file(outdir: Path, model: str, condition: str, layer_idx: int, layer_name: str) -> Path:
    return (
        outdir
        / "decode_checkpoints"
        / safe_name(model)
        / safe_name(condition)
        / f"layer_{layer_idx:03d}__{safe_name(layer_name)}.csv"
    )


def npy_file_usable(path: Path, min_mtime_ns: int | None = None) -> bool:
    try:
        stat = path.stat()
        if min_mtime_ns is not None and stat.st_mtime_ns < min_mtime_ns:
            return False
        arr = np.load(path, mmap_mode="r")
        ok = arr.ndim == 2
        del arr
        return bool(ok)
    except Exception:
        return False


def discover_feature_files(feature_root: Path, conditions: List[str]) -> Dict[str, Dict[str, Dict[int, Path]]]:
    """Return nested mapping: condition -> model -> seed -> pickle_path."""
    out: Dict[str, Dict[str, Dict[int, Path]]] = {}
    for condition in conditions:
        cond_dir = feature_root / condition
        if not cond_dir.exists():
            raise FileNotFoundError(f"Condition directory not found: {cond_dir}")

        out[condition] = {}
        for fpath in sorted(cond_dir.iterdir()):
            if not fpath.is_file():
                continue
            m = FEATURE_RE.match(fpath.name)
            if m is None:
                continue
            model = m.group("model")
            seed = int(m.group("seed"))
            out[condition].setdefault(model, {})[seed] = fpath

    return out


def shared_models(feature_map: Dict[str, Dict[str, Dict[int, Path]]]) -> List[str]:
    model_sets = [set(feature_map[c].keys()) for c in feature_map]
    if not model_sets:
        return []
    return sorted(set.intersection(*model_sets))


def read_cached_layer_order(cache_root: Path, model: str) -> List[str] | None:
    fpath = cache_root / safe_name(model) / "layer_map.json"
    if not fpath.exists():
        return None
    try:
        with open(fpath, "r") as f:
            payload = json.load(f)
        layer_order = payload.get("layer_order")
        if isinstance(layer_order, list):
            return [str(x) for x in layer_order]
    except Exception:
        return None
    return None


def model_layer_cache_complete(
    feature_map: Dict[str, Dict[str, Dict[int, Path]]],
    model: str,
    conditions: List[str],
    cache_root: Path,
    layer_order: List[str],
) -> bool:
    for condition in conditions:
        if model not in feature_map[condition]:
            return False
        for seed, pickle_path in feature_map[condition][model].items():
            source_mtime_ns = pickle_path.stat().st_mtime_ns
            for layer_idx, layer_name in enumerate(layer_order):
                fpath = cache_layer_file(cache_root, model, condition, seed, layer_idx, layer_name)
                if not fpath.exists() or not npy_file_usable(fpath, min_mtime_ns=source_mtime_ns):
                    return False
    return True


def ensure_layer_cache(
    feature_map: Dict[str, Dict[str, Dict[int, Path]]],
    models: List[str],
    conditions: List[str],
    cache_root: Path,
    force_cache: bool = False,
    feature_transform: str = "flatten",
    pool_grid: int = 1,
    channel_axis: str = "auto",
    max_features: int = 65536,
    feature_subset_seed: int = 12345,
) -> Dict[str, List[str]]:
    """Explode each pickle into one .npy per layer and return layer order per model."""
    cache_root.mkdir(parents=True, exist_ok=True)
    layer_order_by_model: Dict[str, List[str]] = {}

    for model in models:
        cached_layer_order = read_cached_layer_order(cache_root, model)

        if cached_layer_order is not None and not force_cache:
            if model_layer_cache_complete(feature_map, model, conditions, cache_root, cached_layer_order):
                print(f"[cache] {model}: complete; reusing cached layer files.", flush=True)
                layer_order_by_model[model] = cached_layer_order
                continue
            print(f"[cache] {model}: incomplete, stale, or corrupt; rebuilding where needed.", flush=True)

        expected_layer_order: List[str] | None = None

        for condition in conditions:
            seed_map = feature_map[condition][model]
            for seed, pickle_path in sorted(seed_map.items()):
                with open(pickle_path, "rb") as f:
                    feats = pickle.load(f)

                if not isinstance(feats, dict):
                    raise TypeError(f"Expected dict/OrderedDict in {pickle_path}, got {type(feats)}")

                layer_order = list(feats.keys())
                if expected_layer_order is None:
                    expected_layer_order = layer_order
                elif layer_order != expected_layer_order:
                    raise ValueError(
                        f"Layer order mismatch for model {model}.\n"
                        f"Expected: {expected_layer_order}\n"
                        f"Found:    {layer_order}\n"
                        f"Problem file: {pickle_path}"
                    )

                source_mtime_ns = pickle_path.stat().st_mtime_ns
                for layer_idx, layer_name in enumerate(layer_order):
                    outpath = cache_layer_file(cache_root, model, condition, seed, layer_idx, layer_name)

                    if outpath.exists() and not force_cache:
                        if npy_file_usable(outpath, min_mtime_ns=source_mtime_ns):
                            continue
                        print(f"[warn] rebuilding incomplete/stale/corrupt cached .npy: {outpath}", flush=True)

                    feature_key = f"{model}::layer_{layer_idx:03d}::{layer_name}"
                    arr = transform_feature_array(
                        feats[layer_name],
                        feature_transform=feature_transform,
                        pool_grid=pool_grid,
                        channel_axis=channel_axis,
                        max_features=max_features,
                        feature_subset_seed=feature_subset_seed,
                        feature_key=feature_key,
                    )
                    atomic_save_npy(outpath, arr)

                del feats
                gc.collect()

        if expected_layer_order is None:
            raise RuntimeError(f"No files found for model {model}")

        layer_order_by_model[model] = expected_layer_order

        layer_map_df = pd.DataFrame({
            "model": model,
            "layer_idx": np.arange(len(expected_layer_order), dtype=int),
            "layer_name": expected_layer_order,
            "layer_label_for_encoding": [f"layer_{i}" for i in range(len(expected_layer_order))],
        })
        model_dir = cache_root / safe_name(model)
        model_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(layer_map_df, model_dir / "layer_map.csv")
        atomic_write_json({
            "layer_order": expected_layer_order,
            "feature_transform": feature_transform,
            "pool_grid": int(pool_grid),
            "channel_axis": channel_axis,
            "max_features": int(max_features),
            "feature_subset_seed": int(feature_subset_seed),
        }, model_dir / "layer_map.json")

    return layer_order_by_model


def file_metadata(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def feature_manifest_fingerprint(
    feature_map: Dict[str, Dict[str, Dict[int, Path]]],
    models: List[str],
    conditions: List[str],
) -> str:
    """Cheap source-file fingerprint using path, size, and mtime."""
    manifest = []
    for condition in sorted(conditions):
        for model in sorted(models):
            for seed, path in sorted(feature_map[condition][model].items()):
                entry = {
                    "condition": condition,
                    "model": model,
                    "seed": int(seed),
                }
                entry.update(file_metadata(path))
                manifest.append(entry)

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def labels_fingerprint(y: np.ndarray) -> str:
    payload = json.dumps(
        [str(v) for v in np.asarray(y)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_run_signature(args: argparse.Namespace, labels_sha256: str, feature_manifest_sha256: str) -> str:
    relevant = {
        "feature_root": str(Path(args.feature_root).expanduser().resolve()),
        "conditions": list(args.conditions),
        "cv_mode": args.cv_mode,
        "seed_policy": args.seed_policy,
        "classifier": args.classifier,
        "C": float(args.C),
        "svd_threshold": int(args.svd_threshold),
        "svd_components": int(args.svd_components),
        "random_state": int(args.random_state),
        "expected_n_classes": int(args.expected_n_classes),
        "labels_sha256": labels_sha256,
        "feature_manifest_sha256": feature_manifest_sha256,
        "feature_transform": args.feature_transform,
        "pool_grid": int(args.pool_grid),
        "channel_axis": args.channel_axis,
        "max_features": int(args.max_features),
        "feature_subset_seed": int(args.feature_subset_seed),
    }
    if args.cv_mode == "stratified_shuffle":
        relevant["n_splits"] = int(args.n_splits)
        relevant["test_size"] = float(args.test_size)

    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "v1_" + hashlib.sha256(payload).hexdigest()[:16]


def load_valid_decode_checkpoint(
    checkpoint_path: Path,
    *,
    expected_rows: int,
    model: str,
    condition: str,
    layer_idx: int,
    layer_name: str,
    cv_mode: str,
    seed_string: str,
    run_signature: str,
) -> pd.DataFrame | None:
    if not checkpoint_path.exists():
        return None

    try:
        df = pd.read_csv(checkpoint_path)
    except Exception:
        return None

    required_cols = {
        "model",
        "condition",
        "layer_idx",
        "layer_name",
        "cv_mode",
        "fold",
        "accuracy",
        "n_seeds",
        "all_seeds",
        "run_signature",
        "checkpoint_version",
    }
    if required_cols - set(df.columns):
        return None
    if len(df) != expected_rows:
        return None
    if df["fold"].nunique(dropna=False) != expected_rows:
        return None

    if not (df["model"].astype(str) == str(model)).all():
        return None
    if not (df["condition"].astype(str) == str(condition)).all():
        return None
    if not (pd.to_numeric(df["layer_idx"], errors="coerce") == int(layer_idx)).all():
        return None
    if not (df["layer_name"].astype(str) == str(layer_name)).all():
        return None
    if not (df["cv_mode"].astype(str) == str(cv_mode)).all():
        return None
    if not (df["all_seeds"].astype(str) == str(seed_string)).all():
        return None
    if not (df["run_signature"].astype(str) == str(run_signature)).all():
        return None
    if not (pd.to_numeric(df["checkpoint_version"], errors="coerce") == CHECKPOINT_VERSION).all():
        return None

    acc = pd.to_numeric(df["accuracy"], errors="coerce")
    if acc.isna().any() or not np.isfinite(acc.to_numpy()).all():
        return None

    return df


def build_classifier(classifier: str, C: float, dual: bool | None = None):
    if classifier == "linear_svc":
        if dual is None:
            dual = False
        return LinearSVC(C=C, dual=dual, max_iter=20000)
    if classifier == "rbf_svc":
        return SVC(C=C, gamma="scale")
    raise ValueError(f"Unknown classifier: {classifier}")


def fit_one_split(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    classifier: str,
    C: float,
    svd_threshold: int,
    svd_components: int,
    random_state: int,
) -> Tuple[float, int]:
    steps = []
    n_features = X_train.shape[1]
    used_svd = 0

    steps.append(("scaler_pre", StandardScaler()))

    if svd_components > 0 and n_features > svd_threshold:
        max_components = min(svd_components, X_train.shape[0] - 1, X_train.shape[1] - 1)
        if max_components >= 2:
            used_svd = int(max_components)
            steps.append(("svd", TruncatedSVD(n_components=max_components, random_state=random_state)))
            steps.append(("scaler_post", StandardScaler()))

    effective_n_features = used_svd if used_svd else n_features
    dual = bool(X_train.shape[0] < effective_n_features)
    steps.append(("clf", build_classifier(classifier, C, dual=dual)))

    pipe = Pipeline(steps)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    return float(accuracy_score(y_test, y_pred)), used_svd


def validate_arrays_and_labels(arrays_by_seed: Dict[int, np.ndarray], y_base: np.ndarray, context: str) -> None:
    if len(arrays_by_seed) == 0:
        raise ValueError(f"No arrays loaded for {context}")

    shapes = {seed: arr.shape for seed, arr in arrays_by_seed.items()}
    n_rows = {shape[0] for shape in shapes.values()}
    n_features = {shape[1] for shape in shapes.values()}

    if len(n_rows) != 1:
        raise ValueError(f"Inconsistent number of rows for {context}: {shapes}")
    if len(n_features) != 1:
        raise ValueError(f"Inconsistent number of features for {context}: {shapes}")

    n_stim = next(iter(n_rows))
    if len(y_base) != n_stim:
        raise ValueError(
            f"Label length mismatch for {context}: got {len(y_base)} labels but feature arrays have {n_stim} rows."
        )


def sklearn_test_size_value(test_size: float):
    if 0 < test_size < 1:
        return float(test_size)
    if float(test_size).is_integer() and test_size >= 1:
        return int(test_size)
    raise ValueError(f"Invalid test_size={test_size}. Use a fraction in (0, 1) or an integer number of samples.")


def expected_n_test(test_size_for_sklearn, n_samples: int) -> int:
    if isinstance(test_size_for_sklearn, float):
        return int(np.ceil(test_size_for_sklearn * n_samples))
    return int(test_size_for_sklearn)


def count_dict(values: np.ndarray) -> str:
    counts = pd.Series(values).value_counts().sort_index()
    return json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True)


def stratified_split_diagnostics(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    seeds: List[int],
    n_stim: int,
    n_classes: int,
    split_idx: int,
) -> Dict[str, object]:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    n_samples = len(y)

    if train_idx.size + test_idx.size != n_samples:
        raise ValueError(
            f"Split {split_idx}: train/test do not cover all samples: "
            f"n_train={train_idx.size}, n_test={test_idx.size}, n_total={n_samples}."
        )
    if np.unique(train_idx).size != train_idx.size:
        raise ValueError(f"Split {split_idx}: duplicate train indices detected.")
    if np.unique(test_idx).size != test_idx.size:
        raise ValueError(f"Split {split_idx}: duplicate test indices detected.")
    if np.intersect1d(train_idx, test_idx).size != 0:
        raise ValueError(f"Split {split_idx}: train/test overlap detected.")

    all_classes = set(pd.Series(y).unique())
    y_train = y[train_idx]
    y_test = y[test_idx]
    train_classes = set(pd.Series(y_train).unique())
    test_classes = set(pd.Series(y_test).unique())

    if len(train_classes) != n_classes or train_classes != all_classes:
        raise ValueError(f"Split {split_idx}: train does not contain all {n_classes} classes.")
    if len(test_classes) != n_classes or test_classes != all_classes:
        raise ValueError(f"Split {split_idx}: test does not contain all {n_classes} classes.")

    train_counts = pd.Series(y_train).value_counts()
    test_counts = pd.Series(y_test).value_counts()
    sample_seed = np.repeat(np.asarray(seeds), n_stim)
    sample_category_row = np.tile(np.arange(n_stim), len(seeds))

    payload = np.concatenate([
        np.sort(train_idx),
        np.array([-1], dtype=np.int64),
        np.sort(test_idx),
    ]).astype(np.int64)
    split_hash = hashlib.sha256(payload.tobytes()).hexdigest()[:16]

    return {
        "split_hash": split_hash,
        "n_unique_train_classes": int(len(train_classes)),
        "n_unique_test_classes": int(len(test_classes)),
        "train_per_class_min": int(train_counts.min()),
        "train_per_class_max": int(train_counts.max()),
        "test_per_class_min": int(test_counts.min()),
        "test_per_class_max": int(test_counts.max()),
        "train_seed_counts_json": count_dict(sample_seed[train_idx]),
        "test_seed_counts_json": count_dict(sample_seed[test_idx]),
        "train_category_row_counts_json": count_dict(sample_category_row[train_idx]),
        "test_category_row_counts_json": count_dict(sample_category_row[test_idx]),
    }


def decode_with_leave_one_seed_out(
    arrays_by_seed: Dict[int, np.ndarray],
    y_base: np.ndarray,
    classifier: str,
    C: float,
    svd_threshold: int,
    svd_components: int,
    random_state: int,
) -> pd.DataFrame:
    seeds = sorted(arrays_by_seed)
    if len(seeds) < 2:
        raise ValueError("leave_one_seed_out requires at least 2 seeds.")

    y_base = np.asarray(y_base)
    n_stim = arrays_by_seed[seeds[0]].shape[0]
    n_classes = int(np.unique(y_base).size)

    rows = []
    for heldout_seed in seeds:
        train_seeds = [s for s in seeds if s != heldout_seed]
        X_train = np.concatenate([arrays_by_seed[s] for s in train_seeds], axis=0).astype(np.float32, copy=False)
        y_train = np.tile(y_base, len(train_seeds))
        X_test = arrays_by_seed[heldout_seed].astype(np.float32, copy=False)
        y_test = y_base.copy()

        if np.unique(y_train).size != n_classes or np.unique(y_test).size != n_classes:
            raise ValueError("Not all classes are present in both train and test for a leave-one-seed-out fold.")

        acc, used_svd = fit_one_split(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            classifier=classifier,
            C=C,
            svd_threshold=svd_threshold,
            svd_components=svd_components,
            random_state=random_state,
        )

        rows.append({
            "fold": f"heldout_seed_{heldout_seed}",
            "heldout_seed": heldout_seed,
            "accuracy": acc,
            "svd_components_used": used_svd,
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "n_stimulus_rows": int(n_stim),
            "n_classes": int(n_classes),
        })

        del X_train, X_test
        gc.collect()

    return pd.DataFrame(rows)


def decode_with_stratified_shuffle(
    arrays_by_seed: Dict[int, np.ndarray],
    y_base: np.ndarray,
    classifier: str,
    C: float,
    svd_threshold: int,
    svd_components: int,
    n_splits: int,
    test_size: float,
    random_state: int,
) -> pd.DataFrame:
    seeds = sorted(arrays_by_seed)
    X = np.concatenate([arrays_by_seed[s] for s in seeds], axis=0).astype(np.float32, copy=False)
    y_base = np.asarray(y_base)
    y = np.tile(y_base, len(seeds))
    n_stim = arrays_by_seed[seeds[0]].shape[0]
    n_classes = int(np.unique(y_base).size)

    counts = pd.Series(y).value_counts()
    if counts.min() < 2:
        raise ValueError(
            "stratified_shuffle needs at least 2 samples per class after concatenating seeds. "
            "Use leave_one_seed_out or add more seeds/repeats."
        )

    n_samples = len(y)
    test_size_for_sklearn = sklearn_test_size_value(test_size)
    n_test = expected_n_test(test_size_for_sklearn, n_samples)
    n_train = n_samples - n_test
    if n_test < n_classes or n_train < n_classes:
        raise ValueError(
            f"test_size={test_size} gives n_train={n_train}, n_test={n_test}, "
            f"but stratification over {n_classes} classes needs at least one example "
            "per class in both train and test. Increase --test-size or use leave_one_seed_out."
        )

    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size_for_sklearn, random_state=random_state)
    rows = []

    for split_idx, (train_idx, test_idx) in enumerate(sss.split(X, y)):
        diagnostics = stratified_split_diagnostics(
            train_idx=train_idx,
            test_idx=test_idx,
            y=y,
            seeds=seeds,
            n_stim=n_stim,
            n_classes=n_classes,
            split_idx=split_idx,
        )

        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        acc, used_svd = fit_one_split(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            classifier=classifier,
            C=C,
            svd_threshold=svd_threshold,
            svd_components=svd_components,
            random_state=random_state + split_idx,
        )

        row = {
            "fold": int(split_idx),
            "heldout_seed": np.nan,
            "accuracy": acc,
            "svd_components_used": used_svd,
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "n_stimulus_rows": int(n_stim),
            "n_classes": int(n_classes),
        }
        row.update(diagnostics)
        rows.append(row)

        del X_train, X_test
        gc.collect()

    del X
    gc.collect()
    return pd.DataFrame(rows)


def cached_layer_shape_dtype(
    cache_root: Path,
    model: str,
    condition: str,
    seed: int,
    layer_idx: int,
    layer_name: str,
) -> Tuple[Tuple[int, ...], np.dtype]:
    fpath = cache_layer_file(cache_root, model, condition, seed, layer_idx, layer_name)
    if not fpath.exists():
        raise FileNotFoundError(f"Cached layer file missing: {fpath}")
    arr = np.load(fpath, mmap_mode="r")
    shape = tuple(arr.shape)
    dtype = np.dtype(arr.dtype)
    del arr
    return shape, dtype


def estimate_cached_layer_gb(
    cache_root: Path,
    model: str,
    condition: str,
    seeds: List[int],
    layer_idx: int,
    layer_name: str,
) -> Tuple[float, Dict[int, Tuple[int, ...]]]:
    total_bytes = 0
    shapes: Dict[int, Tuple[int, ...]] = {}
    for seed in seeds:
        shape, dtype = cached_layer_shape_dtype(cache_root, model, condition, seed, layer_idx, layer_name)
        shapes[seed] = shape
        total_bytes += int(np.prod(shape)) * int(dtype.itemsize)
    return total_bytes / (1024 ** 3), shapes


def finite_check_ok(arr: np.ndarray, mode: str) -> bool:
    if mode == "none":
        return True
    if mode == "all":
        return bool(np.isfinite(arr).all())
    if mode != "sample":
        raise ValueError(f"Unknown finite_check mode: {mode}")

    # For small arrays, check everything. For large arrays, check deterministic slices.
    if arr.size <= 5_000_000:
        return bool(np.isfinite(arr).all())

    row_idx = np.unique(np.r_[0, arr.shape[0] // 2, arr.shape[0] - 1])
    col_idx = np.unique(np.r_[0, arr.shape[1] // 2, arr.shape[1] - 1])
    sample = arr[np.ix_(row_idx, col_idx)]
    return bool(np.isfinite(sample).all())


def load_layer_arrays(
    cache_root: Path,
    model: str,
    condition: str,
    seeds: List[int],
    layer_idx: int,
    layer_name: str,
    finite_check: str = "sample",
) -> Dict[int, np.ndarray]:
    arrays_by_seed = {}
    for seed in seeds:
        fpath = cache_layer_file(cache_root, model, condition, seed, layer_idx, layer_name)
        if not fpath.exists():
            raise FileNotFoundError(f"Cached layer file missing: {fpath}")

        arr = np.load(fpath, mmap_mode=None)
        if arr.ndim != 2:
            raise ValueError(f"Cached array should be 2D after transformation, got shape {arr.shape} in {fpath}")
        if not finite_check_ok(arr, finite_check):
            raise ValueError(f"Non-finite values found in {fpath} using finite_check={finite_check}")

        arrays_by_seed[seed] = arr.astype(np.float32, copy=False)

    return arrays_by_seed


def load_labels(labels_csv: str | None, label_col: str | None, n_stim: int, expected_n_classes: int) -> np.ndarray:
    if labels_csv is None:
        if expected_n_classes > 0 and n_stim != expected_n_classes:
            raise ValueError(
                f"No --labels-csv was provided, so the script would use row index as label. "
                f"That is only safe when there is exactly one row per category. "
                f"Got n_stimulus_rows={n_stim} and expected_n_classes={expected_n_classes}. "
                f"Provide --labels-csv if you have multiple images per category."
            )
        return np.arange(n_stim)

    labels_path = Path(labels_csv).expanduser().resolve()
    labels_df = pd.read_csv(labels_path)

    if label_col is None:
        if "category" in labels_df.columns:
            label_col = "category"
        elif "label" in labels_df.columns:
            label_col = "label"
        elif labels_df.shape[1] == 1:
            label_col = labels_df.columns[0]
        else:
            raise ValueError(f"Could not infer label column from {labels_path}. Pass --label-col explicitly.")

    if label_col not in labels_df.columns:
        raise ValueError(f"Label column '{label_col}' not found in {labels_path}. Columns: {list(labels_df.columns)}")
    if len(labels_df) != n_stim:
        raise ValueError(f"Label CSV has {len(labels_df)} rows but features have {n_stim} rows.")

    y = labels_df[label_col].to_numpy()
    n_classes = int(pd.Series(y).nunique())
    if expected_n_classes > 0 and n_classes != expected_n_classes:
        raise ValueError(f"Expected {expected_n_classes} classes, found {n_classes} in {labels_path} column {label_col}.")

    return y


def summarise(raw_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["model", "condition", "layer_idx", "layer_name", "layer_label_for_encoding", "cv_mode"]
    out = (
        raw_df
        .groupby(group_cols, as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_min=("accuracy", "min"),
            accuracy_max=("accuracy", "max"),
            n_folds=("accuracy", "size"),
            n_classes=("n_classes", "first"),
            n_stimulus_rows=("n_stimulus_rows", "first"),
            n_train=("n_train", "first"),
            n_test=("n_test", "first"),
            n_seeds=("n_seeds", "first"),
            svd_components_used=("svd_components_used", "max"),
        )
    )
    out["chance"] = 1.0 / out["n_classes"]
    return out.sort_values(["model", "condition", "layer_idx"]).reset_index(drop=True)


def make_condition_deltas(raw_df: pd.DataFrame, reference_condition: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    id_cols = ["model", "layer_idx", "layer_name", "layer_label_for_encoding", "cv_mode", "fold"]
    wide = raw_df.pivot_table(index=id_cols, columns="condition", values="accuracy", aggfunc="first")

    if reference_condition not in wide.columns:
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    for condition in wide.columns:
        if condition == reference_condition:
            continue

        valid = wide[[condition, reference_condition]].dropna()
        if valid.empty:
            continue

        delta = valid[condition] - valid[reference_condition]
        tmp = valid.reset_index()[id_cols].copy()
        tmp["condition"] = condition
        tmp["reference_condition"] = reference_condition
        tmp["accuracy_condition"] = valid[condition].to_numpy()
        tmp["accuracy_reference"] = valid[reference_condition].to_numpy()
        tmp["accuracy_delta"] = delta.to_numpy()
        rows.append(tmp)

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    deltas = pd.concat(rows, ignore_index=True)
    group_cols = ["model", "condition", "reference_condition", "layer_idx", "layer_name", "layer_label_for_encoding", "cv_mode"]
    summary = (
        deltas
        .groupby(group_cols, as_index=False)
        .agg(
            delta_mean=("accuracy_delta", "mean"),
            delta_std=("accuracy_delta", "std"),
            delta_min=("accuracy_delta", "min"),
            delta_max=("accuracy_delta", "max"),
            n_paired_folds=("accuracy_delta", "size"),
        )
    )
    summary["delta_sem"] = summary["delta_std"] / np.sqrt(summary["n_paired_folds"])
    summary["delta_ci95_normal_approx"] = 1.96 * summary["delta_sem"]

    return deltas, summary.sort_values(["model", "condition", "layer_idx"]).reset_index(drop=True)


def plot_model(summary_df: pd.DataFrame, model: str, outdir: Path) -> None:
    sub = summary_df[summary_df["model"] == model].sort_values(["condition", "layer_idx"])
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    condition_label_map = {
        "conv_1": "texture",
        "obj": "objects",
        "original": "original",
    }

    for condition, g in sub.groupby("condition"):
        x = g["layer_idx"].to_numpy() + 1
        y = g["accuracy_mean"].to_numpy()
        yerr = g["accuracy_std"].fillna(0.0).to_numpy()
        ax.plot(x, y, marker="o", label=condition_label_map.get(condition, condition))
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.2)

    chance = float(sub["chance"].iloc[0])
    ax.axhline(chance, linestyle="--", linewidth=1.0, alpha=0.8, label=f"chance ({chance:.4f})")
    ax.set_xlabel("Layer #")
    ax.set_ylabel("Accuracy")
    ax.set_title(model)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"{safe_name(model)}_decoding_vs_layer.png", dpi=200)
    plt.close(fig)


def plot_delta_model(delta_summary_df: pd.DataFrame, model: str, outdir: Path) -> None:
    sub = delta_summary_df[delta_summary_df["model"] == model].sort_values(["condition", "layer_idx"])
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for condition, g in sub.groupby("condition"):
        x = g["layer_idx"].to_numpy() + 1
        y = g["delta_mean"].to_numpy()
        yerr = g["delta_ci95_normal_approx"].fillna(0.0).to_numpy()
        ax.plot(x, y, marker="o", label=f"{condition} - {g['reference_condition'].iloc[0]}")
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.2)

    ax.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Layer #")
    ax.set_ylabel("Accuracy delta")
    ax.set_title(f"{model}: condition effect")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"{safe_name(model)}_condition_deltas_vs_layer.png", dpi=200)
    plt.close(fig)


def get_seeds_for_model_condition(
    feature_map: Dict[str, Dict[str, Dict[int, Path]]],
    model: str,
    condition: str,
    conditions: List[str],
    seed_policy: str,
) -> List[int]:
    if seed_policy == "per_condition":
        return sorted(feature_map[condition][model].keys())

    seed_sets = [set(feature_map[c][model].keys()) for c in conditions]
    return sorted(set.intersection(*seed_sets))


def add_checkpoint_metadata(
    raw_df: pd.DataFrame,
    *,
    args: argparse.Namespace,
    model: str,
    condition: str,
    layer_idx: int,
    layer_name: str,
    seeds: List[int],
    seed_string: str,
    run_signature: str,
    labels_sha256: str,
    feature_manifest_sha256: str,
    feature_root: Path,
) -> pd.DataFrame:
    raw_df = raw_df.copy()
    raw_df["model"] = model
    raw_df["condition"] = condition
    raw_df["layer_idx"] = int(layer_idx)
    raw_df["layer_name"] = layer_name
    raw_df["layer_label_for_encoding"] = f"layer_{layer_idx}"
    raw_df["cv_mode"] = args.cv_mode
    raw_df["n_seeds"] = len(seeds)
    raw_df["all_seeds"] = seed_string

    raw_df["run_signature"] = run_signature
    raw_df["checkpoint_version"] = CHECKPOINT_VERSION
    raw_df["classifier"] = args.classifier
    raw_df["C_arg"] = float(args.C)
    raw_df["svd_threshold_arg"] = int(args.svd_threshold)
    raw_df["svd_components_arg"] = int(args.svd_components)
    raw_df["random_state_arg"] = int(args.random_state)
    raw_df["seed_policy"] = args.seed_policy
    raw_df["feature_root"] = str(feature_root)
    raw_df["labels_sha256"] = labels_sha256
    raw_df["feature_manifest_sha256"] = feature_manifest_sha256
    raw_df["feature_transform"] = args.feature_transform
    raw_df["pool_grid"] = int(args.pool_grid)
    raw_df["channel_axis"] = args.channel_axis
    raw_df["max_features"] = int(args.max_features)
    raw_df["feature_subset_seed"] = int(args.feature_subset_seed)

    if args.cv_mode == "stratified_shuffle":
        raw_df["n_splits_arg"] = int(args.n_splits)
        raw_df["test_size_arg"] = float(args.test_size)
    else:
        raw_df["n_splits_arg"] = np.nan
        raw_df["test_size_arg"] = np.nan

    return raw_df


def main() -> None:
    args = parse_args()

    feature_root = Path(args.feature_root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    if args.cache_root is None:
        cache_root = outdir / cache_subdir_name(args)
    else:
        cache_root = Path(args.cache_root).expanduser().resolve()
    plots_dir = outdir / "plots"
    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    feature_map = discover_feature_files(feature_root, args.conditions)

    models = args.models if args.models is not None else shared_models(feature_map)
    if not models:
        raise RuntimeError("No shared models found across the requested conditions.")

    for condition in args.conditions:
        missing = [m for m in models if m not in feature_map[condition]]
        if missing:
            raise ValueError(f"Condition '{condition}' is missing models: {missing}")

    if args.reference_condition not in args.conditions:
        print(f"[warn] reference condition '{args.reference_condition}' is not in --conditions; no deltas will be written.", flush=True)

    print(f"[info] feature root: {feature_root}", flush=True)
    print(f"[info] conditions:   {args.conditions}", flush=True)
    print(f"[info] models:       {models}", flush=True)
    print(f"[info] cv mode:      {args.cv_mode}", flush=True)
    print(f"[info] seed policy:  {args.seed_policy}", flush=True)
    print(f"[info] feature transform: {args.feature_transform}", flush=True)
    if args.feature_transform != "flatten":
        print(f"[info] pool grid/channel/max features: {args.pool_grid}/{args.channel_axis}/{args.max_features}", flush=True)
    print(f"[info] layer cache:  {cache_root}", flush=True)
    if args.s3_out:
        print(f"[info] S3 sync out:  {args.s3_out}", flush=True)
        print(f"[info] S3 sync mode: {'every checkpoint' if args.sync_every_checkpoint else 'final only'}", flush=True)

    layer_order_by_model = ensure_layer_cache(
        feature_map=feature_map,
        models=models,
        conditions=args.conditions,
        cache_root=cache_root,
        force_cache=args.force_cache,
        feature_transform=args.feature_transform,
        pool_grid=args.pool_grid,
        channel_axis=args.channel_axis,
        max_features=args.max_features,
        feature_subset_seed=args.feature_subset_seed,
    )

    first_model = models[0]
    first_condition = args.conditions[0]
    first_seeds = sorted(feature_map[first_condition][first_model].keys())
    first_layer_name = layer_order_by_model[first_model][0]
    first_arrays = load_layer_arrays(cache_root, first_model, first_condition, [first_seeds[0]], 0, first_layer_name, finite_check=args.finite_check)
    n_stim = first_arrays[first_seeds[0]].shape[0]
    y_base = load_labels(args.labels_csv, args.label_col, n_stim, args.expected_n_classes)
    n_classes = int(pd.Series(y_base).nunique())
    print(f"[info] stimulus rows: {n_stim}", flush=True)
    print(f"[info] classes:       {n_classes}", flush=True)
    del first_arrays
    gc.collect()

    labels_sha256 = labels_fingerprint(y_base)
    feature_sha_by_model = {
        model: feature_manifest_fingerprint(feature_map, [model], args.conditions)
        for model in models
    }
    run_signature_by_model = {
        model: make_run_signature(args, labels_sha256, feature_sha_by_model[model])
        for model in models
    }

    checkpoint_paths: List[Path] = []

    for model in models:
        layer_order = layer_order_by_model[model]
        model_feature_sha = feature_sha_by_model[model]
        model_run_signature = run_signature_by_model[model]

        print(f"\n[model] {model} | {len(layer_order)} layers", flush=True)
        print(f"  [signature] {model_run_signature} | feature manifest {model_feature_sha[:16]}", flush=True)

        for condition in args.conditions:
            seeds = get_seeds_for_model_condition(
                feature_map=feature_map,
                model=model,
                condition=condition,
                conditions=args.conditions,
                seed_policy=args.seed_policy,
            )

            if args.cv_mode == "leave_one_seed_out" and len(seeds) < 2:
                raise ValueError(f"{model} | {condition} has only {len(seeds)} usable seed(s); leave-one-seed-out needs >=2.")
            if len(seeds) == 0:
                raise ValueError(f"{model} | {condition} has no usable seeds under seed_policy={args.seed_policy}.")

            seed_string = ",".join(map(str, seeds))
            expected_rows = len(seeds) if args.cv_mode == "leave_one_seed_out" else int(args.n_splits)

            print(f"  [condition] {condition} | seeds={seeds}", flush=True)

            for layer_idx, layer_name in enumerate(layer_order):
                checkpoint_path = decode_checkpoint_file(outdir, model, condition, layer_idx, layer_name)

                if not args.force_decode and checkpoint_path.exists():
                    cached_df = load_valid_decode_checkpoint(
                        checkpoint_path,
                        expected_rows=expected_rows,
                        model=model,
                        condition=condition,
                        layer_idx=layer_idx,
                        layer_name=layer_name,
                        cv_mode=args.cv_mode,
                        seed_string=seed_string,
                        run_signature=model_run_signature,
                    )

                    if cached_df is not None:
                        print(f"    [skip layer {layer_idx}] {layer_name} | checkpoint complete", flush=True)
                        checkpoint_paths.append(checkpoint_path)
                        del cached_df
                        continue

                    print(f"    [recompute layer {layer_idx}] {layer_name} | stale/incomplete checkpoint", flush=True)

                total_gb, shape_by_seed = estimate_cached_layer_gb(
                    cache_root=cache_root,
                    model=model,
                    condition=condition,
                    seeds=seeds,
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                )
                first_shape = shape_by_seed[seeds[0]]
                print(
                    f"    [layer {layer_idx}] {layer_name} | cached shape={first_shape} | "
                    f"{len(seeds)} seeds ~= {total_gb:.2f} GB",
                    flush=True,
                )
                if args.max_decode_array_gb > 0 and total_gb > args.max_decode_array_gb:
                    raise MemoryError(
                        f"Refusing to load {model} | {condition} | {layer_name}: cached arrays across seeds "
                        f"are ~{total_gb:.2f} GB, above --max-decode-array-gb={args.max_decode_array_gb}. "
                        "This is usually what causes a bare 'Killed' message for early VGG layers. "
                        "Use --feature-transform auto_reduce or --feature-transform global_avg_pool with "
                        "--force-cache --force-decode, or raise --max-decode-array-gb if you intentionally "
                        "want exact flattened decoding and have enough RAM."
                    )

                arrays_by_seed = load_layer_arrays(
                    cache_root=cache_root,
                    model=model,
                    condition=condition,
                    seeds=seeds,
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                    finite_check=args.finite_check,
                )
                validate_arrays_and_labels(arrays_by_seed, y_base, f"{model} | {condition} | {layer_name}")

                if args.cv_mode == "leave_one_seed_out":
                    raw_df = decode_with_leave_one_seed_out(
                        arrays_by_seed=arrays_by_seed,
                        y_base=y_base,
                        classifier=args.classifier,
                        C=args.C,
                        svd_threshold=args.svd_threshold,
                        svd_components=args.svd_components,
                        random_state=args.random_state,
                    )
                else:
                    raw_df = decode_with_stratified_shuffle(
                        arrays_by_seed=arrays_by_seed,
                        y_base=y_base,
                        classifier=args.classifier,
                        C=args.C,
                        svd_threshold=args.svd_threshold,
                        svd_components=args.svd_components,
                        n_splits=args.n_splits,
                        test_size=args.test_size,
                        random_state=args.random_state,
                    )

                raw_df = add_checkpoint_metadata(
                    raw_df,
                    args=args,
                    model=model,
                    condition=condition,
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                    seeds=seeds,
                    seed_string=seed_string,
                    run_signature=model_run_signature,
                    labels_sha256=labels_sha256,
                    feature_manifest_sha256=model_feature_sha,
                    feature_root=feature_root,
                )

                atomic_write_csv(raw_df, checkpoint_path)
                checkpoint_paths.append(checkpoint_path)
                print(f"    [saved checkpoint] {checkpoint_path}", flush=True)
                if args.s3_out and args.sync_every_checkpoint:
                    sync_outputs_to_s3(outdir, args.s3_out, reason=f"checkpoint {model} | {condition} | layer {layer_idx}")

                del arrays_by_seed, raw_df
                gc.collect()

    if not checkpoint_paths:
        raise RuntimeError("No decoding results were produced.")

    raw_df = pd.concat([pd.read_csv(p) for p in checkpoint_paths], ignore_index=True)

    layer_map_rows = []
    for model, layer_order in layer_order_by_model.items():
        for layer_idx, layer_name in enumerate(layer_order):
            layer_map_rows.append({
                "model": model,
                "layer_idx": layer_idx,
                "layer_name": layer_name,
                "layer_label_for_encoding": f"layer_{layer_idx}",
            })
    layer_map_df = pd.DataFrame(layer_map_rows)

    summary_df = summarise(raw_df)
    deltas_df, deltas_summary_df = make_condition_deltas(raw_df, args.reference_condition)

    atomic_write_csv(layer_map_df, outdir / "layer_map_all_models.csv")
    atomic_write_csv(raw_df, outdir / "dnn_decoding_raw.csv")
    atomic_write_csv(summary_df, outdir / "dnn_decoding_summary.csv")
    if not deltas_df.empty:
        atomic_write_csv(deltas_df, outdir / "dnn_decoding_condition_deltas_raw.csv")
        atomic_write_csv(deltas_summary_df, outdir / "dnn_decoding_condition_deltas_summary.csv")

    for model in models:
        plot_model(summary_df, model, plots_dir)
        if not deltas_summary_df.empty:
            plot_delta_model(deltas_summary_df, model, plots_dir)

    if args.s3_out:
        sync_outputs_to_s3(outdir, args.s3_out, reason="final outputs")

    print("\n[done] Wrote:", flush=True)
    print(f"  raw folds:      {outdir / 'dnn_decoding_raw.csv'}", flush=True)
    print(f"  summary:        {outdir / 'dnn_decoding_summary.csv'}", flush=True)
    if not deltas_df.empty:
        print(f"  delta raw:      {outdir / 'dnn_decoding_condition_deltas_raw.csv'}", flush=True)
        print(f"  delta summary:  {outdir / 'dnn_decoding_condition_deltas_summary.csv'}", flush=True)
    print(f"  layer map:      {outdir / 'layer_map_all_models.csv'}", flush=True)
    print(f"  plots dir:      {plots_dir}", flush=True)
    print(f"  checkpoints:    {outdir / 'decode_checkpoints'}", flush=True)
    print(f"  layer cache:     {cache_root}", flush=True)
    if args.s3_out:
        print(f"  S3 synced to:    {args.s3_out}", flush=True)


if __name__ == "__main__":
    main()
