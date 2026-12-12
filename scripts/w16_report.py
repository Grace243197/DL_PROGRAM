"""Rebuild the W16 figures and offline Chinese report using only tracked tables."""
from pathlib import Path
import base64
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/w16"
DATA = REPORT / "tables"
FIG = ROOT / "figures/w16"
BLUE, TEAL, RUST, INK = "#246599", "#087A70", "#C55825", "#16334A"
MODELS = ["Frame", "Frame + priors", "GRU", "GRU + priors"]
CELL = ["frame", "frame_prior", "gru", "gru_prior"]
MAPS = ["low_as_alert", "low_as_drowsy", "endpoints_only"]


def save(fig, name):
    FIG.mkdir(exist_ok=True, parents=True)
    path = FIG / (name + ".png")
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.07)
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=.07,
                metadata={"CreationDate": None})
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def binary_plot(frame):
    fig, ax = plt.subplots(figsize=(7.8, 2.45))
    ys = np.arange(3)
    for model, offset, title, color in [("rf_prior", -.14, "RF on 34 priors", TEAL),
                                        ("linear_visual", .14, "Linear visual probe", BLUE)]:
        a = frame.loc[frame.model == model].set_index("mapping").loc[MAPS]
        bounds = np.array([a.macro_f1 - a.macro_f1_lo, a.macro_f1_hi - a.macro_f1])
        ax.errorbar(a.macro_f1, ys + offset, xerr=bounds, fmt="o", color=color,
                    capsize=3, elinewidth=1.8, ms=6, label=title)
    ax.set_yticks(ys, ["Low → alert", "Low → drowsy", "Endpoints only"])
    ax.set_ylim(2.45, -.45)
    ax.set_xlim(.15, .81)
    ax.set_xlabel("Test Macro-F1 with 95% subject bootstrap intervals")
    ax.grid(axis="x", color="#dee6e8")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.48, .99), ncol=2)
    return save(fig, "W16_binary_controls")


def timing_plot(frame):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.45), sharey=True)
    for ax, dev, title in zip(axes, ["cuda", "cpu"], ["RTX 4060 Laptop", "Ryzen 7 8845H · 4 threads"]):
        for scope, shift, label, color in [("model", -.18, "Model only", TEAL),
                                            ("npz_replay", .18, "Saved-window replay", BLUE)]:
            sub = frame[(frame.device == dev) & (frame.scope == scope)].set_index("cell").loc[CELL]
            y = np.arange(4) + shift
            ax.barh(y, sub.mean_ms, .30, color=color, label=label)
            ax.scatter(sub.p95_ms, y, s=12, color=RUST, label="95th percentile" if shift < 0 else None)
        ax.set(yticks=np.arange(4), yticklabels=MODELS, xlim=(0, 41), xlabel="Milliseconds per window")
        ax.set_title(title, fontsize=10, weight="bold")
        ax.grid(axis="x", color="#dee6e8")
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="center", bbox_to_anchor=(.5, -.15))
    return save(fig, "W16_inference_time")


def cam_plot():
    cam = pd.read_csv(DATA / "cam_windows.csv")
    heat = np.load(DATA / "cam_maps.npz", allow_pickle=False)["heatmaps"]
    if heat.shape != (len(cam), 16, 5, 5):
        raise ValueError("CAM tensor/metadata mismatch")
    groups = ["alert", "low_vigilant", "drowsy"]
    # Each column pools four consecutive frames. Each panel pools all 9 subjects and 3 seeds.
    panels = np.stack([heat[cam.truth == g].reshape(-1, 4, 4, 5, 5).mean((0, 2)) for g in groups])
    fig, axes = plt.subplots(3, 4, figsize=(7.4, 3.0))
    for i, (group, title) in enumerate(zip(panels, ["Alert", "Low vigilance", "Drowsy"])):
        for j, values in enumerate(group):
            ax = axes[i, j]
            im = ax.imshow(values, cmap="inferno", vmin=0, vmax=panels.max(),
                           interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(title, rotation=0, labelpad=10, ha="right", va="center")
            if i == 0:
                ax.set_title(f"Frames {4*j}–{4*j+3}", fontsize=9)
    fig.subplots_adjust(left=.21, right=.86, hspace=.16, wspace=.08)
    bar = fig.colorbar(im, ax=axes, fraction=.035, pad=.04)
    bar.set_label("Mean normalized CAM", fontsize=9)
    return save(fig, "W16_cam_grid")


def mask_plot():
    frame = pd.read_csv(DATA / "mask_subjects.csv", dtype={"subject_id": str})
    fig, ax = plt.subplots(figsize=(7.65, 1.6))
    ax.axhline(0, color="#56707F", linewidth=1)
    for kind, name, color, shift in [("eye", "Eye pair", TEAL, -.09), ("mouth", "Mouth", RUST, .09)]:
        rows = frame[frame.kind.eq(kind)].sort_values("subject_id")
        x = np.arange(len(rows))
        ax.scatter(x + shift, rows.excess_drop, color=color, marker="o", s=34, label=name)
    ax.set_xticks(x, rows.subject_id)
    ax.set_ylim(-.29, .36)
    ax.set_yticks([-.2, 0, .2])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Test subject")
    ax.set_ylabel("Extra drop")
    ax.grid(axis="y", color="#dee6e8")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.30), ncol=2)
    return save(fig, "W16_mask_controls")


def tr(values):
    return "<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK,
                         "text.color": INK, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True})
    probes = pd.read_csv(DATA / "uta_binary_summary.csv")
    times = pd.read_csv(DATA / "timing.csv")
    meta = json.loads((DATA / "timing_meta.json").read_text(encoding="utf8"))
    b_rows, t_rows = [], []
    for i, scheme in enumerate(MAPS):
        for model, name in [("rf_prior", "随机森林"), ("linear_visual", "视觉线性探针")]:
            row = probes[(probes.mapping == scheme) & (probes.model == model)].iloc[0]
            b_rows.append(tr([["低警觉归清醒", "低警觉归困倦", "去掉低警觉"][i], name,
                              f"{row.n_test:,}", f"{row.macro_f1:.3f}", f"{row.auc:.3f}",
                              f"{row.balanced_accuracy:.3f}", f"{row.recall_drowsy:.3f}"]))
    for cell, name in zip(CELL, ["帧平均", "帧平均 + 先验", "GRU", "GRU + 先验"]):
        t = times[times.cell == cell].set_index(["device", "scope"])
        g, p, c = t.loc[("cuda", "model")], t.loc[("cuda", "npz_replay")], t.loc[("cpu", "model")]
        t_rows.append(tr([name, f"{int(g.total_params):,}", f"{g.mean_ms:.2f}", f"{c.mean_ms:.2f}",
                          f"{p.mean_ms:.2f}", f"{p.p95_ms:.2f}", f"{p.windows_s:.1f}"]))
    replacements = dict(binary_plot=binary_plot(probes), timing_plot=timing_plot(times),
                        cam_plot=cam_plot(), mask_plot=mask_plot(), binary_rows="".join(b_rows),
                        timing_rows="".join(t_rows), gpu=meta["gpu"])
    page = Path(__file__).with_name("w16_report.template.html").read_text(encoding="utf-8")
    for key, value in replacements.items():
        page = page.replace("{{" + key + "}}", value)
    (REPORT / "W16_report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
