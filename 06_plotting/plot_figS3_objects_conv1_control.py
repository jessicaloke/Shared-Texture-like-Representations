import argparse
from pathlib import Path
import csv
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


PRETTY_MODEL_NAMES = {
    'alexnet': 'AlexNet',
    'resnet18': 'ResNet-18',
    'resnet50': 'ResNet-50',
    'vgg16': 'VGG-16',
    'vit_b_16': 'ViT-B/16',
}

# These defaults match the storage order used by the original 3-condition fits.
DEFAULT_OLD_FEATURE_LABELS = ['texturized', 'object-only', 'original']
DEFAULT_NEW_FEATURE_LABELS = ['texturized-object-only']
DEFAULT_EEG_LABELS = ['texturized', 'object-only', 'original']

# Display order used in the old figure notebooks.
DESIRED_FEATURE_ORDER = ['original', 'texture', 'object', 'texturized-object-only']
DESIRED_EEG_ORDER = ['original', 'texture', 'object']

# Original feature colours from the notebooks, plus one added colour for the
# new reviewer-requested condition. The first three are unchanged.
FEATURE_COLORS = {
    'original': '#980000',
    'texture': '#0b5394',
    'object': '#339966',
    'texturized-object-only': '#d38819',
}

FEATURE_DISPLAY_NAMES = {
    'original': 'Original image features',
    'texture': 'Texture image features',
    'object': 'Object-only image features',
    'texturized-object-only': 'Texturized object-only image features',
}

EEG_DISPLAY_TITLES = {
    'original': 'Subjects viewing originals',
    'texture': 'Subjects viewing textures',
    'object': 'Subjects viewing objects',
}

AVERAGE_MODEL_KEY = '__average_selected_models__'
AVERAGE_MODEL_LABEL = 'Average of selected DNNs'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Plot the original 3 feature conditions alongside the new '
            'texturized-object-only (obj_conv1) condition, using the same '
            'visual style as the original paper/notebook figures.'
        )
    )
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument(
        '--old-root',
        default=None,
        help='Root directory of the original 3-condition modeling results.',
    )
    parser.add_argument(
        '--new-root',
        default=None,
        help='Root directory of the new obj_conv1-only modeling results.',
    )
    parser.add_argument(
        '--out-dir',
        default=None,
        help='Directory where comparison plots will be saved.',
    )
    parser.add_argument(
        '--metrics',
        nargs='*',
        default=['corr', 'r2'],
        choices=['corr', 'r2'],
        help='Which metrics to plot.',
    )
    parser.add_argument(
        '--models',
        nargs='*',
        default=None,
        help='Optional subset of models to plot. Defaults to the intersection of old/new results.',
    )
    parser.add_argument(
        '--seeds',
        nargs='*',
        type=int,
        default=None,
        help='Optional subset of seeds to include. Defaults to the intersection of old/new results.',
    )
    parser.add_argument(
        '--old-feature-labels',
        nargs='*',
        default=DEFAULT_OLD_FEATURE_LABELS,
        help='Labels for the original 3 feature conditions, in storage order.',
    )
    parser.add_argument(
        '--new-feature-labels',
        nargs='*',
        default=DEFAULT_NEW_FEATURE_LABELS,
        help='Labels for the new feature condition(s). Usually just one label.',
    )
    parser.add_argument(
        '--eeg-labels',
        nargs='*',
        default=DEFAULT_EEG_LABELS,
        help='Labels for EEG conditions / subplot order in storage.',
    )
    parser.add_argument(
        '--time-file',
        default=None,
        help='Optional .npy file containing the time axis to use on the x-axis.',
    )
    parser.add_argument(
        '--time-start-ms',
        type=float,
        default=None,
        help='Start of time axis in ms, used with --time-step-ms when --time-file is absent.',
    )
    parser.add_argument(
        '--time-step-ms',
        type=float,
        default=None,
        help='Step size of time axis in ms, used with --time-start-ms when --time-file is absent.',
    )
    parser.add_argument(
        '--hide-bounds',
        action='store_true',
        help='Do not draw the black noise-ceiling band on correlation plots.',
    )
    parser.add_argument(
        '--skip-average-plot',
        action='store_true',
        help='Skip the average-across-models plot.',
    )
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    args.old_root = args.old_root or str(root / "model_fits")
    args.new_root = args.new_root or str(root / "model_fits_obj_conv1")
    args.out_dir = args.out_dir or str(root / "derivatives/figures/S3")
    return args


def metric_to_filename(metric: str) -> str:
    return 'corr_vals.npy' if metric == 'corr' else 'r2_vals.npy'


def seed_dir(seed: int) -> str:
    return f'seed_number-{seed}'


def extract_seed(dirname: str) -> Optional[int]:
    match = re.match(r'^seed_number-(\d+)$', dirname)
    return int(match.group(1)) if match else None


def list_models(root: str) -> Set[str]:
    if not os.path.isdir(root):
        return set()
    return {name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))}


def list_seeds(root: str, model: str) -> Set[int]:
    model_dir = os.path.join(root, model)
    if not os.path.isdir(model_dir):
        return set()

    seeds: Set[int] = set()
    for name in os.listdir(model_dir):
        seed = extract_seed(name)
        if seed is not None and os.path.isdir(os.path.join(model_dir, name)):
            seeds.add(seed)
    return seeds


def ensure_label_count(labels: Sequence[str], expected: int, prefix: str) -> List[str]:
    if len(labels) == expected:
        return list(labels)
    if expected == 1 and len(labels) >= 1:
        return [labels[0]]
    return [f'{prefix} {i + 1}' for i in range(expected)]


def build_time_axis(n_time: int, args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    if args.time_file is not None:
        time_axis = np.load(args.time_file)
        if time_axis.ndim != 1 or time_axis.shape[0] != n_time:
            raise ValueError(
                f'Loaded time axis has shape {time_axis.shape}, expected ({n_time},).'
            )
        return np.asarray(time_axis), 'Time (ms)'

    if args.time_start_ms is not None and args.time_step_ms is not None:
        time_axis = args.time_start_ms + args.time_step_ms * np.arange(n_time)
        return time_axis, 'Time (ms)'

    # Match the original notebooks: default to a -100…500 ms epoch.
    return np.linspace(-100.0, 500.0, n_time), 'Time (ms)'


def load_result_arrays(root: str, model: str, seed: int, metric: str):
    base = os.path.join(root, model, seed_dir(seed))
    metric_path = os.path.join(base, metric_to_filename(metric))
    bounds_path = os.path.join(base, 'bounds.npy')

    if not os.path.exists(metric_path):
        raise FileNotFoundError(metric_path)
    if not os.path.exists(bounds_path):
        raise FileNotFoundError(bounds_path)

    metric_arr = np.load(metric_path)
    bounds_arr = np.load(bounds_path)
    return metric_arr, bounds_arr


def reshape_metric_by_condition(
    metric_arr: np.ndarray,
    n_eeg_conditions: int,
) -> np.ndarray:
    """
    Convert [n_feature_x_condition, time, part, cv] to
    [n_feature_conditions, n_eeg_conditions, time, part, cv].
    """
    if metric_arr.ndim != 4:
        raise ValueError(f'Expected 4D metric array, got shape {metric_arr.shape}.')
    if metric_arr.shape[0] % n_eeg_conditions != 0:
        raise ValueError(
            'First dimension of metric array is not divisible by the number of EEG conditions: '
            f'{metric_arr.shape[0]} vs {n_eeg_conditions}.'
        )

    n_feature_conditions = metric_arr.shape[0] // n_eeg_conditions
    return metric_arr.reshape(n_feature_conditions, n_eeg_conditions, *metric_arr.shape[1:])


def reduce_metric_for_plot(stacked: np.ndarray) -> np.ndarray:
    """
    stacked shape: [seed, feature_condition, eeg_condition, time, participant, cv]
    returns: [feature_condition, eeg_condition, time]
    """
    return np.nanmean(stacked, axis=(0, 4, 5))


def reduce_bounds_for_plot(stacked_bounds: np.ndarray) -> np.ndarray:
    """
    stacked_bounds shape: [seed, bound_type, eeg_condition, time, participant, cv]
    returns: [bound_type, eeg_condition, time]
    """
    return np.nanmean(stacked_bounds, axis=(0, 4, 5))


def prettify_model_name(model: str) -> str:
    return PRETTY_MODEL_NAMES.get(model, model)


def save_summary_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_label(label: str) -> str:
    raw = label.strip().lower()
    squashed = re.sub(r'[^a-z0-9]+', '', raw)

    # Hybrid condition must be checked before generic texture/object matching.
    hybrid_keys = {
        'texturizedobjectonly',
        'textureobjectonly',
        'texturedobjectonly',
        'texobjectonly',
        'texturizedobjonly',
        'objecttextureonly',
        'objconv1',
        'objectsconv11000',
    }
    if squashed in hybrid_keys or (
        'textur' in raw and ('object' in raw or 'obj' in raw) and 'only' in raw
    ):
        return 'texturized-object-only'

    if squashed in {'original', 'orig', 'og'} or 'original' in raw:
        return 'original'
    if squashed in {'texture', 'textures', 'texturized', 'tex'} or 'textur' in raw:
        return 'texture'
    if squashed in {'object', 'objects', 'objectonly', 'obj', 'objonly'} or 'object' in raw:
        return 'object'
    return squashed


def display_feature_name(label: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(normalize_label(label), label)


def display_eeg_title(label: str) -> str:
    canon = normalize_label(label)
    if canon in EEG_DISPLAY_TITLES:
        return EEG_DISPLAY_TITLES[canon]
    return f'Subjects viewing {label}'


def display_order_indices(labels: Sequence[str], desired_order: Sequence[str]) -> List[int]:
    canon = [normalize_label(lbl) for lbl in labels]
    used: Set[int] = set()
    ordered: List[int] = []

    for desired in desired_order:
        for idx, name in enumerate(canon):
            if idx not in used and name == desired:
                ordered.append(idx)
                used.add(idx)

    for idx in range(len(labels)):
        if idx not in used:
            ordered.append(idx)
    return ordered


def display_color(label: str) -> str:
    canon = normalize_label(label)
    if canon in FEATURE_COLORS:
        return FEATURE_COLORS[canon]
    return '#444444'


def preferred_xticks(time_axis: np.ndarray) -> Optional[np.ndarray]:
    preferred = np.array([0.0, 200.0, 400.0])
    if np.min(time_axis) <= 0.0 and np.max(time_axis) >= 400.0:
        return preferred
    return None


def dynamic_ylim(metric: str, metric_arr: np.ndarray, bounds_arr: Optional[np.ndarray]) -> Tuple[float, float, Optional[List[float]]]:
    if metric == 'corr':
        max_data = np.nanmax(metric_arr) if np.any(np.isfinite(metric_arr)) else np.nan
        max_bound = np.nanmax(bounds_arr) if bounds_arr is not None and np.any(np.isfinite(bounds_arr)) else np.nan
        target_max = np.nanmax([0.6, max_data, max_bound]) if np.any(np.isfinite([0.6, max_data, max_bound])) else 0.6
        if target_max <= 0.6:
            return -0.01, 0.6, [0.0, 0.2, 0.4, 0.6]
        upper = float(np.ceil((target_max + 0.05) / 0.1) * 0.1)
        ticks = list(np.arange(0.0, upper + 1e-9, 0.2))
        return -0.01, upper, ticks

    finite_vals = metric_arr[np.isfinite(metric_arr)]
    if finite_vals.size == 0:
        return -0.01, 0.1, None
    lower = float(min(-0.01, np.nanmin(finite_vals) - 0.02))
    upper = float(np.nanmax(finite_vals) + 0.02)
    if lower == upper:
        upper = lower + 0.05
    return lower, upper, None


def build_legend_handles(feature_labels: Sequence[str], metric: str, hide_bounds: bool) -> List[object]:
    handles: List[object] = []
    for label in feature_labels:
        handles.append(
            Line2D([0], [0], color=display_color(label), lw=3, label=display_feature_name(label))
        )
    if metric == 'corr' and not hide_bounds:
        handles.append(Patch(facecolor='k', edgecolor='k', alpha=0.3, label='Noise ceiling'))
    return handles


def plot_styled_comparison(
    *,
    mean_metric: np.ndarray,
    mean_bounds: np.ndarray,
    time_axis: np.ndarray,
    metric: str,
    feature_labels_storage: Sequence[str],
    eeg_labels_storage: Sequence[str],
    out_png: str,
    out_pdf: str,
    title: str,
    hide_bounds: bool,
) -> None:
    eeg_order = display_order_indices(eeg_labels_storage, DESIRED_EEG_ORDER)
    feature_order = display_order_indices(feature_labels_storage, DESIRED_FEATURE_ORDER)

    n_panels = len(eeg_order)
    fig_width = 16 if n_panels == 3 else max(5.3 * n_panels, 6.0)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_width, 8), sharey=True)
    if n_panels == 1:
        axes = [axes]
    else:
        axes = list(np.ravel(axes))

    ymin, ymax, yticks = dynamic_ylim(
        metric,
        mean_metric,
        None if hide_bounds or metric != 'corr' else mean_bounds,
    )
    xticks = preferred_xticks(time_axis)

    for plot_pos, eeg_idx in enumerate(eeg_order):
        ax = axes[plot_pos]
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylim([ymin, ymax])
        if yticks is not None:
            ax.set_yticks(yticks)

        if xticks is not None:
            ax.set_xticks(xticks)
            ax.set_xticklabels([str(int(x)) for x in xticks])

        ax.tick_params(axis='x', labelsize=14)
        ax.tick_params(axis='y', labelsize=14)

        if plot_pos == 1 or (n_panels == 1 and plot_pos == 0):
            ax.set_xlabel('Time (ms)', fontsize=18)
        if plot_pos == 0:
            ax.set_ylabel('Pearson $R$' if metric == 'corr' else r'$R^2$', fontsize=18)

        for feat_idx in feature_order:
            ax.plot(
                time_axis,
                mean_metric[feat_idx, eeg_idx, :],
                color=display_color(feature_labels_storage[feat_idx]),
                lw=3,
            )

        if metric == 'corr' and not hide_bounds:
            ax.fill_between(
                time_axis,
                mean_bounds[0, eeg_idx, :],
                mean_bounds[1, eeg_idx, :],
                color='k',
                alpha=0.3,
            )

        ax.set_title(display_eeg_title(eeg_labels_storage[eeg_idx]), fontsize=14)

    legend_handles = build_legend_handles(
        [feature_labels_storage[idx] for idx in feature_order],
        metric=metric,
        hide_bounds=hide_bounds,
    )
    fig.legend(
        handles=legend_handles,
        loc='lower center',
        ncol=min(len(legend_handles), 5),
        fontsize=14,
        bbox_to_anchor=(0.5, -0.08),
        frameon=False,
    )

    plt.subplots_adjust(wspace=0.3, bottom=0.18, top=0.84)
    fig.suptitle(title, fontsize=20)
    fig.savefig(out_png, dpi=600, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)


def prepare_model_result(
    *,
    args: argparse.Namespace,
    metric: str,
    model: str,
) -> Optional[Dict[str, object]]:
    old_seeds = list_seeds(args.old_root, model)
    new_seeds = list_seeds(args.new_root, model)
    common_seeds = old_seeds & new_seeds
    if args.seeds is not None:
        common_seeds &= set(args.seeds)
    common_seeds = sorted(common_seeds)

    if not common_seeds:
        return None

    combined_by_seed: List[np.ndarray] = []
    bounds_by_seed: List[np.ndarray] = []
    old_feature_count: Optional[int] = None
    new_feature_count: Optional[int] = None
    n_eeg_conditions: Optional[int] = None

    for seed in common_seeds:
        old_metric, old_bounds = load_result_arrays(args.old_root, model, seed, metric)
        new_metric, new_bounds = load_result_arrays(args.new_root, model, seed, metric)

        if old_bounds.ndim != 5 or new_bounds.ndim != 5:
            raise ValueError(
                f'Bounds arrays must be 5D. Got old={old_bounds.shape}, new={new_bounds.shape}.'
            )

        this_n_eeg = old_bounds.shape[1]
        if new_bounds.shape[1] != this_n_eeg:
            raise ValueError(
                'Old and new results disagree on the number of EEG conditions: '
                f'{old_bounds.shape[1]} vs {new_bounds.shape[1]}.'
            )

        if n_eeg_conditions is None:
            n_eeg_conditions = this_n_eeg
        elif n_eeg_conditions != this_n_eeg:
            raise ValueError('Inconsistent number of EEG conditions across seeds.')

        old_metric_rs = reshape_metric_by_condition(old_metric, n_eeg_conditions)
        new_metric_rs = reshape_metric_by_condition(new_metric, n_eeg_conditions)

        if old_feature_count is None:
            old_feature_count = old_metric_rs.shape[0]
        elif old_feature_count != old_metric_rs.shape[0]:
            raise ValueError('Inconsistent number of old feature conditions across seeds.')

        if new_feature_count is None:
            new_feature_count = new_metric_rs.shape[0]
        elif new_feature_count != new_metric_rs.shape[0]:
            raise ValueError('Inconsistent number of new feature conditions across seeds.')

        combined_by_seed.append(np.concatenate([old_metric_rs, new_metric_rs], axis=0))
        # Bounds are data-dependent rather than feature-dependent. Keep the original
        # bounds so the new plots align with the original 3-condition figure style.
        bounds_by_seed.append(old_bounds)

    if n_eeg_conditions is None or old_feature_count is None or new_feature_count is None:
        return None

    combined_stack = np.stack(combined_by_seed, axis=0)
    bounds_stack = np.stack(bounds_by_seed, axis=0)

    mean_metric = reduce_metric_for_plot(combined_stack)
    mean_bounds = reduce_bounds_for_plot(bounds_stack)
    time_axis, x_label = build_time_axis(mean_metric.shape[2], args)

    eeg_labels_storage = ensure_label_count(args.eeg_labels, n_eeg_conditions, 'EEG condition')
    old_feature_labels = ensure_label_count(
        args.old_feature_labels,
        old_feature_count,
        'Original feature condition',
    )
    new_feature_labels = ensure_label_count(
        args.new_feature_labels,
        new_feature_count,
        'New feature condition',
    )

    return {
        'model': model,
        'common_seeds': common_seeds,
        'mean_metric': mean_metric,
        'mean_bounds': mean_bounds,
        'time_axis': time_axis,
        'x_label': x_label,
        'feature_labels_storage': old_feature_labels + new_feature_labels,
        'eeg_labels_storage': eeg_labels_storage,
    }


def summarise_result(
    *,
    rows: List[Dict[str, object]],
    result: Dict[str, object],
    metric: str,
    model_key: str,
    model_label: str,
) -> None:
    mean_metric = result['mean_metric']
    time_axis = result['time_axis']
    feature_labels = result['feature_labels_storage']
    eeg_labels = result['eeg_labels_storage']
    common_seeds = result['common_seeds']

    feature_order = display_order_indices(feature_labels, DESIRED_FEATURE_ORDER)
    eeg_order = display_order_indices(eeg_labels, DESIRED_EEG_ORDER)

    for feat_idx in feature_order:
        for eeg_idx in eeg_order:
            trace = mean_metric[feat_idx, eeg_idx]
            if np.all(np.isnan(trace)):
                peak_value = np.nan
                peak_time = np.nan
            else:
                peak_idx = int(np.nanargmax(trace))
                peak_value = float(trace[peak_idx])
                peak_time = float(time_axis[peak_idx])

            rows.append(
                {
                    'metric': metric,
                    'model': model_key,
                    'model_pretty': model_label,
                    'shared_seeds': ','.join(map(str, common_seeds)) if isinstance(common_seeds, list) else str(common_seeds),
                    'feature_condition_storage': feature_labels[feat_idx],
                    'feature_condition_display': display_feature_name(feature_labels[feat_idx]),
                    'eeg_condition_storage': eeg_labels[eeg_idx],
                    'eeg_condition_display': display_eeg_title(eeg_labels[eeg_idx]),
                    'peak_value': peak_value,
                    'peak_time_ms': peak_time,
                    'n_timepoints': int(mean_metric.shape[2]),
                }
            )


def average_results_across_models(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not results:
        raise ValueError('No results provided for averaging.')

    ref_metric = results[0]['mean_metric']
    ref_bounds = results[0]['mean_bounds']
    ref_time = results[0]['time_axis']
    ref_feature_labels = list(results[0]['feature_labels_storage'])
    ref_eeg_labels = list(results[0]['eeg_labels_storage'])

    for result in results[1:]:
        if result['mean_metric'].shape != ref_metric.shape:
            raise ValueError('Cannot average across models with different metric shapes.')
        if result['mean_bounds'].shape != ref_bounds.shape:
            raise ValueError('Cannot average across models with different bounds shapes.')
        if not np.allclose(result['time_axis'], ref_time):
            raise ValueError('Cannot average across models with different time axes.')
        if list(result['feature_labels_storage']) != ref_feature_labels:
            raise ValueError('Cannot average across models with different feature labels.')
        if list(result['eeg_labels_storage']) != ref_eeg_labels:
            raise ValueError('Cannot average across models with different EEG labels.')

    all_metrics = np.stack([r['mean_metric'] for r in results], axis=0)
    all_bounds = np.stack([r['mean_bounds'] for r in results], axis=0)

    union_seeds = sorted({seed for r in results for seed in r['common_seeds']})
    return {
        'model': AVERAGE_MODEL_KEY,
        'common_seeds': union_seeds,
        'mean_metric': np.nanmean(all_metrics, axis=0),
        'mean_bounds': np.nanmean(all_bounds, axis=0),
        'time_axis': ref_time,
        'x_label': results[0]['x_label'],
        'feature_labels_storage': ref_feature_labels,
        'eeg_labels_storage': ref_eeg_labels,
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    old_models = list_models(args.old_root)
    new_models = list_models(args.new_root)

    if args.models is None:
        models = sorted(old_models & new_models)
    else:
        models = [m for m in args.models if m in old_models and m in new_models]

    if not models:
        raise RuntimeError(
            'No models were found in both old and new results roots. '
            f'old_root={args.old_root}, new_root={args.new_root}'
        )

    summary_rows: List[Dict[str, object]] = []

    for metric in args.metrics:
        print(f'\nPlotting metric: {metric}')
        prepared_results: List[Dict[str, object]] = []

        for model in models:
            result = prepare_model_result(args=args, metric=metric, model=model)
            if result is None:
                print(f'  - skipping {model}: no shared seeds between old and new results.')
                continue

            prepared_results.append(result)

            out_png = os.path.join(args.out_dir, f'{model}_{metric}_with_obj_conv1.png')
            out_pdf = os.path.join(args.out_dir, f'{model}_{metric}_with_obj_conv1.pdf')
            title = (
                f'Representational alignment of {prettify_model_name(model)}\n\n'
            )

            plot_styled_comparison(
                mean_metric=result['mean_metric'],
                mean_bounds=result['mean_bounds'],
                time_axis=result['time_axis'],
                metric=metric,
                feature_labels_storage=result['feature_labels_storage'],
                eeg_labels_storage=result['eeg_labels_storage'],
                out_png=out_png,
                out_pdf=out_pdf,
                title=title,
                hide_bounds=args.hide_bounds,
            )
            print(f'  - saved {out_png}')
            print(f'  - saved {out_pdf}')

            summarise_result(
                rows=summary_rows,
                result=result,
                metric=metric,
                model_key=model,
                model_label=prettify_model_name(model),
            )

        if prepared_results and not args.skip_average_plot:
            avg_result = average_results_across_models(prepared_results)
            out_png = os.path.join(args.out_dir, f'average_selected_models_{metric}_with_obj_conv1.png')
            out_pdf = os.path.join(args.out_dir, f'average_selected_models_{metric}_with_obj_conv1.pdf')
            title = 'Representational alignment average of selected DNNs\n\n'
            plot_styled_comparison(
                mean_metric=avg_result['mean_metric'],
                mean_bounds=avg_result['mean_bounds'],
                time_axis=avg_result['time_axis'],
                metric=metric,
                feature_labels_storage=avg_result['feature_labels_storage'],
                eeg_labels_storage=avg_result['eeg_labels_storage'],
                out_png=out_png,
                out_pdf=out_pdf,
                title=title,
                hide_bounds=args.hide_bounds,
            )
            print(f'  - saved {out_png}')
            print(f'  - saved {out_pdf}')

            summarise_result(
                rows=summary_rows,
                result=avg_result,
                metric=metric,
                model_key=AVERAGE_MODEL_KEY,
                model_label=AVERAGE_MODEL_LABEL,
            )

    summary_path = os.path.join(args.out_dir, 'comparison_summary.csv')
    save_summary_csv(summary_path, summary_rows)
    print(f'\nSaved summary table: {summary_path}')


if __name__ == '__main__':
    main()
