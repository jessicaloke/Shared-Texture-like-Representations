#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DEFAULT_FILE_COND_ORDER = ["texture", "objects", "original"]
DEFAULT_FIGURE_COND_ORDER = ["original", "texture", "objects"]
COND_LABELS = {
    "original": "Original",
    "texture": "Texture",
    "objects": "Objects",
}
COND_COLORS = {
    "original": "#b2182b",
    "texture": "#2166ac",
    "objects": "#1b9e77",
}
MODEL_COLORS = {
    "alexnet": "#1f77b4",
    "resnet18": "#8c1d40",
    "resnet50": "#2fbf71",
    "vgg16": "#56b4e9",
    "vit_b_16": "#d98c10",
}
MODEL_LABELS = {
    "alexnet": "AlexNet",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "vgg16": "VGG-16",
    "vit_b_16": "ViT-B/16",
}
STATE_FACE = {
    "Intact": "white",
    "Scrambled": "#d9d9d9",
}
STATE_TICKLABELS = {
    "Intact": "Intact\n(trained-model RDM)",
    "Scrambled": "Scrambled\n(control)",
}

if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Aggregate intact and scrambled RSA fits across networks/seeds and plot them "
            "in a manuscript-style summary figure."
        )
    )
    p.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Root directory created by fit_models_scrambled_faster.py",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to save figures and CSVs (default: derivatives/figures/S2)",
    )
    p.add_argument(
        "--out-stem",
        type=str,
        default="scrambled_control_v2",
        help="Prefix used for output files",
    )
    p.add_argument(
        "--sampling-rate",
        type=float,
        default=256.0,
        help="Sampling rate in Hz for AUC scaling",
    )
    p.add_argument(
        "--tmin-ms",
        type=float,
        default=0.0,
        help="Start time of the saved correlation arrays, in ms",
    )
    p.add_argument(
        "--crop-start-ms",
        type=float,
        default=0.0,
        help="Crop start in ms before plotting/AUC",
    )
    p.add_argument(
        "--crop-end-ms",
        type=float,
        default=500.0,
        help="Crop end in ms before plotting/AUC",
    )
    p.add_argument(
        "--figure-cond-order",
        nargs="+",
        default=DEFAULT_FIGURE_COND_ORDER,
        help="Condition order in the figure, e.g. original texture objects",
    )
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--no-paired-lines",
        action="store_true",
        help="Do not connect intact and scrambled points from the same model/seed",
    )
    p.add_argument(
        "--free-y-bottom",
        action="store_true",
        help="Allow independent y-limits across the bottom-row time-course panels.",
    )
    p.add_argument(
        "--free-y-top",
        action="store_true",
        help="Allow independent y-limits across the top-row AUC panels.",
    )
    args = p.parse_args()
    root = args.project_dir.expanduser().resolve()
    args.results_dir = args.results_dir or root / "model_fits_scrambled_control"
    args.out_dir = args.out_dir or root / "derivatives/figures/S2"
    return args


def infer_condition_order(seed_dir: Path) -> List[str]:
    summary_path = seed_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path, "r") as f:
            summary = json.load(f)
        conds = summary.get("conditions")
        if isinstance(conds, list) and len(conds) == 3:
            return conds
    return DEFAULT_FILE_COND_ORDER


def model_seed_dirs(results_dir: Path) -> List[Path]:
    seed_dirs: List[Path] = []
    for model_dir in sorted(results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        seed_dirs.extend(sorted(model_dir.glob("seed_number-*")))
    return seed_dirs


def seed_from_dirname(name: str) -> int:
    return int(name.split("-")[-1])


def sem(a: np.ndarray, axis: int = 0) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    n = a.shape[axis]
    if n <= 1:
        return np.zeros(a.shape[1:], dtype=float)
    return np.nanstd(a, axis=axis, ddof=1) / np.sqrt(n)


def load_and_crop(
    seed_dir: Path,
    tmin_ms: float,
    crop_start_ms: float | None,
    crop_end_ms: float | None,
    sampling_rate: float,
):
    intact = np.load(seed_dir / "corr_vals_matching.npy")
    scrambled = np.load(seed_dir / "corr_vals_matching_scrambled.npy")

    n_time = intact.shape[1]
    time_ms = tmin_ms + (np.arange(n_time) / sampling_rate) * 1000.0

    keep = np.ones(n_time, dtype=bool)
    if crop_start_ms is not None:
        keep &= time_ms >= crop_start_ms
    if crop_end_ms is not None:
        keep &= time_ms <= crop_end_ms

    intact = intact[:, keep, :, :]
    scrambled = scrambled[:, :, keep, :, :]
    time_ms = time_ms[keep]
    time_s = time_ms / 1000.0
    return intact, scrambled, time_ms, time_s


def build_tables(
    results_dir: Path,
    figure_cond_order: List[str],
    tmin_ms: float,
    crop_start_ms: float | None,
    crop_end_ms: float | None,
    sampling_rate: float,
):
    rows = []
    curves: Dict[str, Dict[str, List[np.ndarray]]] = {
        cond: {"Intact": [], "Scrambled": []} for cond in figure_cond_order
    }

    time_ms_ref = None
    time_s_ref = None

    for seed_dir in model_seed_dirs(results_dir):
        intact_path = seed_dir / "corr_vals_matching.npy"
        scrambled_path = seed_dir / "corr_vals_matching_scrambled.npy"
        if not intact_path.exists() or not scrambled_path.exists():
            continue

        model = seed_dir.parent.name
        seed = seed_from_dirname(seed_dir.name)
        file_cond_order = infer_condition_order(seed_dir)

        intact, scrambled, time_ms, time_s = load_and_crop(
            seed_dir=seed_dir,
            tmin_ms=tmin_ms,
            crop_start_ms=crop_start_ms,
            crop_end_ms=crop_end_ms,
            sampling_rate=sampling_rate,
        )

        if time_ms_ref is None:
            time_ms_ref = time_ms
            time_s_ref = time_s
        else:
            if len(time_ms_ref) != len(time_ms) or not np.allclose(time_ms_ref, time_ms):
                raise ValueError(
                    f"Time axes differ across result folders. First axis has length {len(time_ms_ref)}, "
                    f"but {seed_dir} has length {len(time_ms)}."
                )

        for cond in figure_cond_order:
            if cond not in file_cond_order:
                raise ValueError(f"Condition '{cond}' not found in {seed_dir}: {file_cond_order}")
            ci = file_cond_order.index(cond)

            intact_curve = np.nanmean(intact[ci], axis=(1, 2))
            scrambled_curve = np.nanmean(scrambled[ci], axis=(0, 2, 3))

            curves[cond]["Intact"].append(intact_curve)
            curves[cond]["Scrambled"].append(scrambled_curve)

            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "condition": cond,
                    "state": "Intact",
                    "auc": float(np.trapezoid(intact_curve, x=time_s_ref)),
                }
            )
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "condition": cond,
                    "state": "Scrambled",
                    "auc": float(np.trapezoid(scrambled_curve, x=time_s_ref)),
                }
            )

    if time_ms_ref is None or time_s_ref is None:
        raise FileNotFoundError(f"No valid result folders found inside {results_dir}")

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No rows were aggregated. Check the result directory structure.")

    return df, curves, time_ms_ref, time_s_ref


def style_boxplot(bp, facecolor: str):
    for box in bp["boxes"]:
        box.set(facecolor=facecolor, edgecolor="black", linewidth=1.2)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set(color="black", linewidth=1.2)


def compute_global_limits(arrays: List[np.ndarray], min_floor: float | None = None) -> tuple[float, float]:
    vals = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (-0.01, 0.01)
    lo = float(vals.min())
    hi = float(vals.max())
    if min_floor is not None:
        lo = min(lo, float(min_floor))
    if hi <= lo:
        pad = 0.01
    else:
        pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def add_architecture_legend(fig, df: pd.DataFrame, anchor=(0.5, -0.01)) -> None:
    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=6,
            markerfacecolor=MODEL_COLORS[m], markeredgecolor="none",
            label=MODEL_LABELS.get(m, m),
        )
        for m in MODEL_COLORS
        if (df["model"] == m).any()
    ]
    if handles:
        fig.legend(
            handles=handles,
            ncol=min(5, len(handles)),
            frameon=False,
            loc="center",
            bbox_to_anchor=anchor,
        )



def plot_overview(
    df: pd.DataFrame,
    curves: Dict[str, Dict[str, List[np.ndarray]]],
    time_ms: np.ndarray,
    out_path: Path,
    dpi: int,
    figure_cond_order: List[str],
    no_paired_lines: bool = False,
    free_y_bottom: bool = False,
    free_y_top: bool = False,
):
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25])

    axes_auc = []
    axes_tc = []
    for i in range(3):
        if i == 0:
            axes_auc.append(fig.add_subplot(gs[0, i]))
            axes_tc.append(fig.add_subplot(gs[1, i]))
        else:
            axes_auc.append(fig.add_subplot(gs[0, i], sharey=None if free_y_top else axes_auc[0]))
            axes_tc.append(fig.add_subplot(gs[1, i], sharey=None if free_y_bottom else axes_tc[0]))

    state_order = ["Intact", "Scrambled"]
    x_positions = np.array([0.0, 1.0])
    box_width = 0.55

    top_limit_arrays: List[np.ndarray] = []
    bottom_limit_arrays: List[np.ndarray] = []

    for ax_auc, ax_tc, cond in zip(axes_auc, axes_tc, figure_cond_order):
        cond_df = df[df["condition"] == cond].copy()

        for state, xpos in zip(state_order, x_positions):
            sub = cond_df[cond_df["state"] == state].copy()
            vals = sub["auc"].to_numpy()
            top_limit_arrays.append(vals)
            bp = ax_auc.boxplot(
                vals,
                positions=[xpos],
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            style_boxplot(bp, STATE_FACE[state])

            sub = sub.sort_values(["model", "seed"]).reset_index(drop=True)
            if len(sub) > 0:
                jitter = np.linspace(-0.08, 0.08, len(sub))
                for j, row in sub.iterrows():
                    ax_auc.scatter(
                        xpos + jitter[j],
                        row["auc"],
                        s=28,
                        color=MODEL_COLORS.get(row["model"], "black"),
                        edgecolor="none",
                        zorder=3,
                    )

        if not no_paired_lines:
            wide = cond_df.pivot(index=["model", "seed"], columns="state", values="auc").reset_index()
            for _, r in wide.iterrows():
                ax_auc.plot(
                    x_positions,
                    [r["Intact"], r["Scrambled"]],
                    color="0.82",
                    linewidth=0.9,
                    zorder=1,
                )

        ax_auc.set_xticks(x_positions)
        ax_auc.set_xticklabels([STATE_TICKLABELS[s] for s in state_order])
        ax_auc.set_title(f"Subjects viewing {COND_LABELS.get(cond, cond).lower()}")
        ax_auc.axhline(0, color="0.9", linewidth=0.8)
        if ax_auc is axes_auc[0]:
            ax_auc.set_ylabel("AUC")
        else:
            ax_auc.set_ylabel("")

        intact_stack = np.stack(curves[cond]["Intact"], axis=0)
        scrambled_stack = np.stack(curves[cond]["Scrambled"], axis=0)
        bottom_limit_arrays.extend([intact_stack, scrambled_stack])

        intact_mean = np.nanmean(intact_stack, axis=0)
        intact_sem = sem(intact_stack, axis=0)
        # scrambled_mean = np.nanmean(scrambled_stack, axis=0)
        # scrambled_sem = sem(scrambled_stack, axis=0)
        
        cond_color = COND_COLORS.get(cond, "black")
        ax_tc.plot(time_ms, intact_mean, color=cond_color, linewidth=2.2, label="Intact")
        ax_tc.fill_between(
            time_ms,
            intact_mean - intact_sem,
            intact_mean + intact_sem,
            color=cond_color,
            alpha=0.18,
            linewidth=0,
        )

        # ax_tc.plot(time_ms, scrambled_mean, color="0.2", linewidth=1.8, linestyle="--", label="Scrambled")
        # ax_tc.fill_between(
        #     time_ms,
        #     scrambled_mean - scrambled_sem,
        #     scrambled_mean + scrambled_sem,
        #     color="0.6",
        #     alpha=0.15,
        #     linewidth=0,
        # )
        scrambled_stack = np.stack(curves[cond]["Scrambled"], axis=0)
        # shape: n_model_seed_runs × time
        
        scrambled_mean = np.nanmean(scrambled_stack, axis=0)
        scrambled_lo = np.nanpercentile(scrambled_stack, 2.5, axis=0)
        scrambled_hi = np.nanpercentile(scrambled_stack, 97.5, axis=0)
        
        ax_tc.plot(
            time_ms,
            scrambled_mean,
            color="0.2",
            linewidth=1.8,
            linestyle="--",
            label="Scrambled",
        )
        
        ax_tc.fill_between(
            time_ms,
            scrambled_lo,
            scrambled_hi,
            color="0.6",
            alpha=0.2,
            linewidth=0,
        )

        ax_tc.set_title(f"Subjects viewing {COND_LABELS.get(cond, cond).lower()}")
        ax_tc.set_xlabel("Time (ms)")
        ax_tc.axhline(0, color="0.85", linewidth=0.8)
        if ax_tc is axes_tc[0]:
            ax_tc.set_ylabel("Pearson r")
        else:
            ax_tc.set_ylabel("")
        ax_tc.legend(frameon=False, loc="upper right")

    if not free_y_top:
        ylim_top = compute_global_limits(top_limit_arrays, min_floor=0.0)
        for ax in axes_auc:
            ax.set_ylim(*ylim_top)

    if not free_y_bottom:
        ylim_bottom = compute_global_limits(bottom_limit_arrays, min_floor=-0.01)
        for ax in axes_tc:
            ax.set_ylim(*ylim_bottom)

    add_architecture_legend(fig, df)

    fig.suptitle(
        "Representational alignment: intact RDMs vs scrambled RDM control\n",
        fontsize=16,
        y=1.02,
    )

    fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df, curves, time_ms, _ = build_tables(
        results_dir=args.results_dir,
        figure_cond_order=args.figure_cond_order,
        tmin_ms=args.tmin_ms,
        crop_start_ms=args.crop_start_ms,
        crop_end_ms=args.crop_end_ms,
        sampling_rate=args.sampling_rate,
    )

    df["model_label"] = df["model"].map(lambda m: MODEL_LABELS.get(m, m))
    df["condition_label"] = df["condition"].map(lambda c: COND_LABELS.get(c, c))
    df = df.sort_values(["condition", "state", "model", "seed"]).reset_index(drop=True)

    csv_path = out_dir / f"{args.out_stem}_auc_long.csv"
    summary_path = out_dir / f"{args.out_stem}_auc_summary.csv"
    fig_path = out_dir / f"{args.out_stem}_overview"

    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby(["condition", "state"], as_index=False)
        .agg(mean_auc=("auc", "mean"), std_auc=("auc", "std"), n=("auc", "size"))
    )
    summary["condition_label"] = summary["condition"].map(lambda c: COND_LABELS.get(c, c))
    summary.to_csv(summary_path, index=False)

    plot_overview(
        df=df,
        curves=curves,
        time_ms=time_ms,
        out_path=fig_path,
        dpi=args.dpi,
        figure_cond_order=args.figure_cond_order,
        no_paired_lines=args.no_paired_lines,
        free_y_bottom=args.free_y_bottom,
        free_y_top=args.free_y_top,
    )

    print(f"Loaded {df[['model', 'seed']].drop_duplicates().shape[0]} model/seed runs")
    print(f"Saved figure to: {fig_path.with_suffix('.png')}")
    print(f"Saved long-form AUC table to: {csv_path}")
    print(f"Saved summary AUC table to: {summary_path}")


if __name__ == "__main__":
    main()
