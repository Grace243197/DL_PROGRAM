"""Render the three W14 figures from portable, seed-level test results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from report_figure_style import CLASS_NAMES, PALETTE, ROOT, apply_style, save_figure


CELLS = {"frame": "Frame", "frame_prior": "Frame + prior", "gru": "GRU", "gru_prior": "GRU + prior"}
CONDITIONS = {
    "original": "Original", "low_light": "Low light", "motion_blur": "Motion blur",
    "eye_occlusion": "Eye mask", "mouth_occlusion": "Mouth mask",
}
REGIMES = {"clean": "Clean training", "uniform5": "Matched training (uniform5)"}
SEEDS = [42, 43, 44]
CLASSES = ["alert", "low_vigilant", "drowsy"]
SHARES = [f"pred_{name}" for name in CLASSES]
KEY = ["cell", "seed", "condition"]
BLUE, ORANGE = PALETTE["blue_main"], "#A34C17"
FIGURES = ROOT / "figures" / "w14"
SOURCE = FIGURES / "source_data"


def read_experiments(directory):
    parts = []
    for regime, stem in [("clean", "eval_main_clean_models"), ("uniform5", "eval_augmix_uniform5")]:
        rows = pd.read_csv(directory / f"{stem}.csv").query("split == 'test'").copy()
        # Independently recover the predicted shares from the class counts.
        confusion = pd.read_csv(directory / f"{stem}_confusion.csv")
        counts = confusion.groupby(["checkpoint", *KEY, "pred_class"])["count"].sum().unstack()
        keys = ["checkpoint", *KEY]
        counts = counts.loc[rows.set_index(keys).index, CLASSES]
        np.testing.assert_array_equal(counts.sum(axis=1), rows.n_windows)
        np.testing.assert_allclose(counts.div(counts.sum(axis=1), axis=0), rows[SHARES], atol=1e-12)
        parts.append(rows[["checkpoint", *KEY, "macro_f1", *SHARES]].assign(regime=regime))
    prior = pd.read_csv(directory / "prior_reliance.csv", usecols=["checkpoint", *KEY, "prior_mode", "macro_f1"])
    return pd.concat(parts, ignore_index=True), prior


def check_grid(frame, levels):
    """Require exactly one finite observation at each planned combination."""
    expected = pd.MultiIndex.from_product(levels.values(), names=list(levels))
    actual = frame.set_index(list(levels)).index
    if actual.has_duplicates or len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError(f"Incomplete, duplicate or unexpected rows for {list(levels)}")
    if not frame.macro_f1.between(0, 1).all():
        raise ValueError("Invalid window-level Macro-F1")


def prepare(evaluation, prior):
    check_grid(evaluation, dict(regime=REGIMES, cell=CELLS, seed=SEEDS, condition=CONDITIONS))
    check_grid(prior, dict(cell=["frame_prior", "gru_prior"], seed=SEEDS, condition=CONDITIONS,
                           prior_mode=["real", "zero"]))
    shares = evaluation[SHARES]
    if not np.isfinite(shares).all().all() or not shares.apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Invalid predicted class share")
    np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-12)
    clean_f1 = evaluation.query("regime == 'clean'").set_index(["checkpoint", *KEY]).macro_f1
    real_f1 = prior.query("prior_mode == 'real'").set_index(["checkpoint", *KEY]).macro_f1
    np.testing.assert_allclose(real_f1, clean_f1.loc[real_f1.index], atol=1e-7)
    # Subtract before aggregating. Both rows must come from the same checkpoint.
    pair = ["regime", "cell", "seed", "checkpoint"]
    original = evaluation.query("condition == 'original'").set_index(pair).macro_f1
    delta = evaluation.join(original.rename("original"), on=pair, validate="many_to_one")
    if delta.original.isna().any():
        raise ValueError("No original-condition baseline for a checkpoint")
    delta["delta"] = delta.macro_f1 - delta.original
    modes = prior.pivot(index=["checkpoint", *KEY], columns="prior_mode", values="macro_f1")
    sensitivity = (modes.real - modes.zero).rename("delta").reset_index()
    if sensitivity.delta.isna().any():
        raise ValueError("Unpaired real and train-mean prior runs")
    return delta, sensitivity


def plot_delta(ax, frame, groups, conditions, colors):
    for offset, (key, label), color, marker in zip([-.13, .13], groups.items(), colors, ["o", "s"]):
        stats = frame.xs(key).reindex(conditions)
        ax.errorbar(np.arange(len(conditions)) + offset, stats["mean"], yerr=stats["std"],
                    fmt=marker, color=color, markersize=5, capsize=3, linewidth=1.35, label=label)
    ax.axhline(0, color="#5B6671", linewidth=.9)
    ax.set_xticks(range(len(conditions)), [CONDITIONS[key] for key in conditions])
    ax.set_xlim(-.5, len(conditions) - .5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E0E5EB", linewidth=.7)


def export(fig, output, stem):
    save_figure(fig, output / stem, formats=("pdf", "png", "svg"), dpi=300)


def draw_figures(delta, sensitivity, output):
    damaged = list(CONDITIONS)[1:]
    output.mkdir(parents=True, exist_ok=True)
    main_table = delta.groupby(["cell", "regime", "condition"]).agg(
        n_seeds=("seed", "nunique"), macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"), delta_mean=("delta", "mean"), delta_sd=("delta", "std")
    )
    main_table.to_csv(output / "corruption_main_table.csv")
    stats = main_table.rename(columns={"delta_mean": "mean", "delta_sd": "std"})
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.11, top=.80, hspace=.56, wspace=.21)
    fig.suptitle("Change in Macro-F1 under visual corruption", y=.975, fontweight="bold", fontsize=14)
    for ax, (cell, label) in zip(axes.flat, CELLS.items()):
        plot_delta(ax, stats.loc[cell], REGIMES, damaged, [BLUE, ORANGE])
        ax.set_title(label, loc="left", fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Δ Macro-F1")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .917), ncol=2)
    fig.text(.095, .025, "Paired change from each checkpoint’s original test score. Points and bars show mean ± SD across three seeds.")
    export(fig, output, "w14_corruption_delta")

    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    fig.subplots_adjust(left=.12, right=.97, bottom=.21, top=.76)
    fig.suptitle("Sensitivity to replacing the priors", y=.97, fontweight="bold", fontsize=14)
    stats = sensitivity.groupby(["cell", "condition"]).delta.agg(["mean", "std"])
    stats.rename(columns={"mean": "prior_delta_mean", "std": "prior_delta_sd"}).to_csv(
        output / "prior_ablation_table.csv"
    )
    plot_delta(ax, stats, {c: CELLS[c] for c in ("frame_prior", "gru_prior")},
               list(CONDITIONS), [BLUE, ORANGE])
    ax.set_ylabel("Macro-F1 with real priors\nminus train-mean priors")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .90), ncol=2)
    fig.text(.12, .045, "Clean-trained checkpoints. Points and bars show mean ± SD of the paired change across three seeds.")
    export(fig, output, "w14_prior_ablation")

    mouth = delta.query("condition == 'mouth_occlusion'").groupby(["regime", "cell"])[SHARES].mean()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65), sharey=True)
    fig.subplots_adjust(left=.155, right=.975, bottom=.23, top=.73, wspace=.13)
    fig.suptitle("Predicted classes under mouth occlusion", y=.97, fontweight="bold", fontsize=14)
    for ax, (regime, label) in zip(axes, REGIMES.items()):
        left = np.zeros(len(CELLS))
        for column, name, color, ink in zip(SHARES, CLASS_NAMES, [BLUE, "#ABC8E1", "#E2DFD9"],
                                            ["white", "#172532", "#272727"]):
            values = mouth.loc[regime].loc[list(CELLS), column].to_numpy()
            ax.barh(range(len(CELLS)), values, left=left, height=.6, color=color, label=name)
            for row, share in enumerate(values):
                ax.text(left[row] + share / 2, row, f"{share:.0%}", color=ink,
                        ha="center", va="center", fontsize=7)
            left += values
        ax.set_yticks(range(len(CELLS)), list(CELLS.values()))
        ax.set_ylim(len(CELLS) - .5, -.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(label, fontweight="bold", pad=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .89), ncol=3)
    fig.text(.155, .06, "Share of held-out windows assigned to each class, averaged across three seeds. Labels are rounded.")
    export(fig, output, "w14_mouth_predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-experiments", type=Path, metavar="DIR",
                        help="Refresh the portable source CSVs from the canonical W14 evaluation files.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    evaluation_path = args.source_dir / "evaluation_by_seed.csv"
    prior_path = args.source_dir / "prior_ablation_by_seed.csv"
    if args.from_experiments:
        evaluation, prior = read_experiments(args.from_experiments)
    else:
        evaluation, prior = pd.read_csv(evaluation_path), pd.read_csv(prior_path)
    delta, sensitivity = prepare(evaluation, prior)
    if args.from_experiments:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        evaluation.sort_values(["regime", *KEY]).to_csv(evaluation_path, index=False)
        prior.sort_values([*KEY, "prior_mode"]).to_csv(prior_path, index=False)
    apply_style()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 9})
    draw_figures(delta, sensitivity, args.output_dir)


if __name__ == "__main__":
    main()
