"""Shared publication style and QA-aware export for the W13 report figures.

The two figure scripts import this module so that fonts, palette, physical
size, and the panel-alignment gate stay identical.

Panel-alignment QA uses the external nature-figure helper. Set
``NATURE_FIGURE_SCRIPTS`` to its ``scripts`` directory before rendering a
multi-panel figure; the helper is not vendored into this repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parents[1]

# One restrained blue family: the primary (subject-disjoint) series is dark,
# the within-subject reference is a soft tint of the same hue.
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_soft": "#B4C0E4",
    "neutral_mid": "#767676",
    "neutral_light": "#D8D8D8",
    "neutral_dark": "#272727",
    "white": "#FFFFFF",
}

CLASS_NAMES = ("Alert", "Low-vigilant", "Drowsy")


def apply_style() -> None:
    """Apply compact journal-style rcParams (7 pt body, editable text)."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def add_panel_label(
    ax: plt.Axes,
    label: str,
    *,
    x: float = 0.0,
    y: float = 1.0,
    x_offset_pt: float = -4.0,
    y_offset_pt: float = 3.0,
    fontsize: float = 8,
) -> None:
    """Place a bold lowercase panel label at a fixed physical offset."""
    offset = ScaledTranslation(
        x_offset_pt / 72.0,
        y_offset_pt / 72.0,
        ax.figure.dpi_scale_trans,
    )
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
    )


def load_alignment_helper():
    helper_dir = os.environ.get("NATURE_FIGURE_SCRIPTS")
    if helper_dir:
        sys.path.insert(0, helper_dir)
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError as exc:  # pragma: no cover - depends on local QA install
        raise RuntimeError(
            "Multi-panel alignment QA requires the nature-figure helper. "
            "Set NATURE_FIGURE_SCRIPTS to the directory containing "
            "audit_panel_alignment.py, or render with --no-alignment-qa."
        ) from exc
    return require_matplotlib_panel_alignment


def save_figure(
    fig: plt.Figure,
    out_base: Path | str,
    *,
    formats: Sequence[str] = ("svg", "pdf", "png", "tiff"),
    dpi: int = 600,
    pad_inches: float = 0.0,
    alignment_options: dict[str, Any] | None = None,
) -> list[Path]:
    """Export a figure, optionally running the blocking panel-alignment gate.

    ``alignment_options`` is passed to ``require_matplotlib_panel_alignment``
    (``axes``, ``panel_ids``, ``row_groups``, ``exclude_axes``, ...). When
    ``pad_inches`` is non-zero the page is cropped to the content plus padding;
    otherwise the exact figure size is preserved.
    """
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()

    if alignment_options is not None:
        require = load_alignment_helper()
        require(
            fig,
            json_out=str(base) + ".alignment.json",
            overlay_svg=str(base) + ".alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
            **alignment_options,
        )

    saved: list[Path] = []
    for fmt in formats:
        path = base.with_suffix(f".{fmt}")
        kwargs: dict[str, Any] = {"facecolor": "white"}
        if pad_inches:
            kwargs["bbox_inches"] = "tight"
            kwargs["pad_inches"] = pad_inches
        else:
            kwargs["bbox_inches"] = None
        if fmt in {"png", "tiff", "jpg"}:
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def write_source_csv(rows: Iterable[dict[str, Any]], path: Path | str, columns: Sequence[str]) -> Path:
    """Write a small source-data CSV without a pandas dependency."""
    import csv

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    return target
