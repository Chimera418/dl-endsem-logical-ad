"""Generate all 6 publication-quality 300-DPI figures for the Endsem Capstone Report.

Reads directly from Google Drive runs directory (e.g., /content/drive/MyDrive/DL_Endsem_Team11/runs)
and writes PNG figures into <out_dir> (default: <runs_dir>/report_plots).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

CATEGORIES = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
CAT_SHORT = {
    "breakfast_box": "Breakfast Box",
    "juice_bottle": "Juice Bottle",
    "pushpins": "Pushpins",
    "screw_bag": "Screw Bag",
    "splicing_connectors": "Splicing Conn.",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_run_json(runs_dir: Path, run_name: str) -> Dict | None:
    p = runs_dir / run_name / "test_results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fig1_a2_a3_sota_comparison(out_dir: Path) -> None:
    methods = [
        "ComAD\n(A2)",
        "CSAD\n(A3)",
        "SALAD\n(A3)",
        "GCAD\n(A2)",
        "LogiCo\n(A3)",
        "PUAD\n(A2 Ref)",
        "E01_200ep\n(Ours Base)",
        "E15_CC\n(Ours Lite)",
        "E21_FPN+CC+Tr\n(Ours Final)",
    ]
    comb_mean = [64.22, 73.12, 73.48, 82.20, 87.21, 87.56, 89.64, 90.74, 90.88]
    pooled = [66.88, 75.31, 74.77, 79.24, 81.93, 83.30, 84.07, 85.33, 87.36]

    x = np.arange(len(methods))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    bars1 = ax.bar(x - w / 2, comb_mean, w, label="Combined Mean AUROC (Primary)", color="#1f4e79")
    bars2 = ax.bar(x + w / 2, pooled, w, label="Pooled Raw AUROC (Secondary, 1,136 imgs)", color="#e07a22")

    # Highlight our final champion bars
    bars1[-1].set_color("#0b7a3e")
    bars2[-1].set_color("#2ca02c")

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.axhline(87.56, color="#1f4e79", linestyle="--", linewidth=1.0, alpha=0.6, label="A2 PUAD Combined Mean (87.56%)")
    ax.set_ylabel("Logical Anomaly I-AUROC (%)")
    ax.set_title("Combined 5-Category Logical Anomaly Detection: Published A2/A3 Baselines vs. Team 11 Proposed Models")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9.2)
    ax.set_ylim(58, 96.5)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.savefig(out_dir / "fig1_a2_a3_sota_comparison.png")
    plt.close(fig)


def fig2_phase_progression_ablation(out_dir: Path) -> None:
    runs = [
        ("A2 PUAD", 87.56, 83.30, "#7f7f7f"),
        ("E01_200ep\n(Ph A/B)", 89.64, 84.07, "#4c72b0"),
        ("E04_EffB0\n(Best Ph B*)", 81.01, 75.40, "#c44e52"),
        ("E14_NL\n(Ph C #2)", 90.03, 86.11, "#8172b3"),
        ("E15_CC\n(Ph C Win)", 90.74, 85.33, "#8172b3"),
        ("E16_FPN\n(Ph D Win)", 90.33, 87.84, "#dd8452"),
        ("E18_Trans\n(Ph E Win)", 90.26, 85.40, "#55a868"),
        ("E19_Mamba\n(Ph E Co)", 90.25, 87.33, "#55a868"),
        ("E20\nFPN+CC", 89.73, 85.33, "#937860"),
        ("E22\n+Mamba", 89.27, 86.43, "#c44e52"),
        ("E21 (FINAL)\nFPN+CC+Tr", 90.88, 87.36, "#0b7a3e"),
    ]
    labels = [r[0] for r in runs]
    means = [r[1] for r in runs]
    pools = [r[2] for r in runs]
    colors = [r[3] for r in runs]

    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.plot(x, means, marker="o", linewidth=2.3, markersize=7.5, color="#1f4e79", label="Combined Mean AUROC (Primary)")
    ax.plot(x, pools, marker="s", linewidth=2.0, markersize=6.8, linestyle="--", color="#e07a22", label="Pooled Raw AUROC (Secondary)")

    for i, (m, p, c) in enumerate(zip(means, pools, colors)):
        ax.scatter([i], [m], color=c, s=70, zorder=5)
        ax.text(i, m + 0.45, f"{m:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#111")
        ax.text(i, p - 0.95, f"{p:.2f}%", ha="center", va="top", fontsize=8.0, color="#b35900")

    ax.axhline(89.64, color="#4c72b0", linestyle=":", linewidth=1.1, alpha=0.7, label="Controlled Baseline E01_200ep (89.64%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Logical Anomaly I-AUROC (%)")
    ax.set_title("Systematic Phase-by-Phase Progression & Final Integration Ablation (Phases A–F)")
    ax.set_ylim(72.5, 93.8)
    ax.legend(loc="lower right", fontsize=9.2)
    fig.savefig(out_dir / "fig2_phase_progression_ablation.png")
    plt.close(fig)


def fig3_roc_curves_comparison(runs_dir: Path, out_dir: Path) -> None:
    milestones = [
        ("E01_PUAD_200ep", "E01 Baseline (89.64%)", "#636363", "--"),
        ("E15_CrissCross", "E15 CrissCross (90.74%)", "#8172b3", "-."),
        ("E16_FPN", "E16 FPN (90.33%)", "#dd8452", ":"),
        ("E18_Transformer", "E18 Transformer (90.26%)", "#2b8cbe", "-."),
        ("E21_FPN_CrissCross_Transformer", "E21 Final Winner (90.88%)", "#0b7a3e", "-"),
    ]
    dfs: Dict[str, pd.DataFrame] = {}
    for run_id, _, _, _ in milestones:
        p = runs_dir / run_id / "test_scores.csv"
        if p.exists():
            dfs[run_id] = pd.read_csv(p)

    if not dfs:
        print("[warn] No test_scores.csv found for fig3; skipping.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8))
    panels = [(cat, CAT_SHORT[cat]) for cat in CATEGORIES] + [("POOLED", "Pooled All 5 Categories (1,136 imgs)")]

    for ax, (key, title) in zip(axes.flat, panels):
        for run_id, label, color, ls in milestones:
            if run_id not in dfs:
                continue
            df = dfs[run_id]
            sub = df if key == "POOLED" else df[df["category"] == key]
            fpr, tpr, _ = roc_curve(sub["label"], sub["score"])
            auc = roc_auc_score(sub["label"], sub["score"]) * 100.0
            lw = 2.6 if run_id == "E21_FPN_CrissCross_Transformer" else 1.5
            short_name = label.split(" (")[0]
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{short_name} ({auc:.2f}%)")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Logical-Only Test ROC Curves Across Key Architectural Milestones (MVTec LOCO AD)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_roc_curves_comparison.png")
    plt.close(fig)


def fig4_training_val_loss_curves(runs_dir: Path, out_dir: Path) -> None:
    milestones = [
        ("E01_PUAD_200ep", "E01_PUAD_200ep (val=1.052)", "#636363"),
        ("E15_CrissCross", "E15_CrissCross (val=1.009)", "#8172b3"),
        ("E16_FPN", "E16_FPN (val=1.087)", "#dd8452"),
        ("E18_Transformer", "E18_Transformer (val=0.821)", "#2b8cbe"),
        ("E19_Mamba", "E19_Mamba (val=0.881)", "#d95f02"),
        ("E20_FPN_CrissCross", "E20_FPN_CC (val=0.845)", "#937860"),
        ("E21_FPN_CrissCross_Transformer", "E21_FPN_CC_Trans (val=0.768)", "#0b7a3e"),
        ("E22_FPN_CrissCross_Mamba", "E22_FPN_CC_Mamba (val=0.812)", "#c44e52"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    plotted = 0
    for run_id, label, color in milestones:
        p = runs_dir / run_id / "loss_history.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        lw = 2.5 if run_id == "E21_FPN_CrissCross_Transformer" else 1.4
        alpha = 1.0 if run_id in ("E21_FPN_CrissCross_Transformer", "E01_PUAD_200ep", "E15_CrissCross") else 0.8
        ax1.plot(df["epoch"], df["train_loss"], label=label, color=color, linewidth=lw, alpha=alpha)
        ax2.plot(df["epoch"], df["val_loss"], label=label, color=color, linewidth=lw, alpha=alpha)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("[warn] No loss_history.csv found for fig4; skipping.")
        return

    ax1.set_title("Training Loss (Hard Mining + AE + STAE + Penalty)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Total Training Loss")
    ax1.set_ylim(0.5, 6.0)
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.set_title("Validation Distillation Loss (Checkpointing Metric)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.set_ylim(0.65, 4.5)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Stage 1 Training & Validation Convergence Across Phases A–F (200 Epochs, AdamW Cosine)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "fig4_training_val_loss_curves.png")
    plt.close(fig)


def fig5_pareto_efficiency(out_dir: Path) -> None:
    # (label, params_m, lat_ms, comb_mean, pooled, phase_color)
    pts = [
        ("E01_200ep", 8.058, 10.00, 89.64, 84.07, "#4c72b0"),
        ("E02_Res18", 24.090, 7.51, 74.10, 69.95, "#c44e52"),
        ("E03_Dense121", 16.284, 33.69, 79.65, 78.03, "#c44e52"),
        ("E04_EffB0", 8.765, 19.43, 81.01, 75.40, "#c44e52"),
        ("E05_ConvNeXt", 57.546, 14.96, 71.91, 70.51, "#c44e52"),
        ("E07_ECA", 8.058, 10.19, 89.63, 85.58, "#8172b3"),
        ("E12_GCT", 8.059, 10.22, 89.98, 84.04, "#8172b3"),
        ("E14_NonLocal", 8.189, 10.79, 90.03, 86.11, "#8172b3"),
        ("E15_CrissCross", 8.140, 11.09, 90.74, 85.33, "#6a3d9a"),
        ("E16_FPN", 9.747, 11.59, 90.33, 87.84, "#dd8452"),
        ("E17_BiFPN", 9.165, 11.83, 90.31, 83.72, "#dd8452"),
        ("E18_Trans", 10.358, 10.80, 90.26, 85.40, "#2b8cbe"),
        ("E19_Mamba", 9.736, 12.72, 90.25, 87.33, "#2b8cbe"),
        ("E20_FPN+CC", 9.829, 12.75, 89.73, 85.33, "#937860"),
        ("E21_FINAL", 12.129, 13.45, 90.88, 87.36, "#0b7a3e"),
        ("E22_Mamba", 11.507, 15.61, 89.27, 86.43, "#937860"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left: Zoomed high-performing cluster (Params vs Combined Mean)
    hi = [p for p in pts if p[3] >= 88.5]
    for name, params, lat, mean, pool, col in hi:
        s = 170 if name in ("E21_FINAL", "E15_CrissCross") else 80
        m = "*" if name == "E21_FINAL" else ("D" if name == "E15_CrissCross" else "o")
        ax1.scatter(params, mean, s=s, c=col, marker=m, edgecolors="black", linewidths=0.7, zorder=4)
        dy = 0.08 if name not in ("E07_ECA", "E19_Mamba", "E20_FPN+CC") else -0.14
        ax1.annotate(name, (params, mean + dy), fontsize=8.2, fontweight="bold" if name in ("E21_FINAL", "E15_CrissCross") else "normal", ha="center")

    # Pareto frontier (Params)
    pf_p = sorted([(8.058, 89.64), (8.059, 89.98), (8.140, 90.74), (12.129, 90.88)])
    ax1.plot([p[0] for p in pf_p], [p[1] for p in pf_p], linestyle="--", color="#0b7a3e", linewidth=1.4, alpha=0.8, label="Pareto Frontier")
    ax1.set_title("Accuracy vs. Model Size (High-Performing PDN-S Family)")
    ax1.set_xlabel("Total Parameters (Millions)")
    ax1.set_ylabel("Combined Mean AUROC (%)")
    ax1.set_xlim(7.5, 13.0)
    ax1.set_ylim(89.0, 91.25)
    ax1.legend(loc="lower right")

    # Right: Latency vs Combined Mean (zoomed)
    for name, params, lat, mean, pool, col in hi:
        s = 170 if name in ("E21_FINAL", "E15_CrissCross") else 80
        m = "*" if name == "E21_FINAL" else ("D" if name == "E15_CrissCross" else "o")
        ax2.scatter(lat, mean, s=s, c=col, marker=m, edgecolors="black", linewidths=0.7, zorder=4)
        dy = 0.08 if name not in ("E07_ECA", "E19_Mamba", "E20_FPN+CC") else -0.14
        ax2.annotate(name, (lat, mean + dy), fontsize=8.2, fontweight="bold" if name in ("E21_FINAL", "E15_CrissCross") else "normal", ha="center")

    pf_l = sorted([(10.00, 89.64), (10.22, 89.98), (10.80, 90.26), (11.09, 90.74), (13.45, 90.88)])
    ax2.plot([p[0] for p in pf_l], [p[1] for p in pf_l], linestyle="--", color="#0b7a3e", linewidth=1.4, alpha=0.8, label="Pareto Frontier")
    ax2.set_title("Accuracy vs. Solo NVIDIA L4 Inference Latency")
    ax2.set_xlabel("Inference Latency (ms / image, batch=1)")
    ax2.set_ylabel("Combined Mean AUROC (%)")
    ax2.set_xlim(9.5, 16.5)
    ax2.set_ylim(89.0, 91.25)
    ax2.legend(loc="lower right")

    fig.suptitle("Pareto Efficiency Frontier: Peak Accuracy (E21) vs. Ultra-Lightweight Edge (E15)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "fig5_pareto_efficiency.png")
    plt.close(fig)


def fig6_individual_vs_combined_collapse(out_dir: Path) -> None:
    labels = ["Breakfast\nBox", "Juice\nBottle", "Pushpins", "Screw\nBag", "Splicing\nConn.", "Category\nMean", "Pooled\n(1,136)"]
    # Delta = Combined (1 Model) - Individual (5 Models) in percentage points
    a2_delta = [-0.48, -2.30, -10.10, -6.62, -0.58, -4.02, -3.00]
    e21_delta = [+1.36, -2.05, +1.29, +1.64, -0.90, +0.27, +2.52]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    b1 = ax.bar(x - w / 2, a2_delta, w, label="A2 Original PUAD (Comb - Ind)", color="#c44e52")
    b2 = ax.bar(x + w / 2, e21_delta, w, label="Team 11 E21_FPN_CC_Trans (Comb - Ind)", color="#0b7a3e")

    for b in list(b1) + list(b2):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.22 if h >= 0 else -0.25
        ax.text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")

    ax.axhline(0.0, color="black", linewidth=1.1)
    ax.axvline(4.5, color="#888888", linestyle=":", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Multi-Category Shift: Δ (Combined − Individual) [pp]")
    ax.set_title("Eliminating Multi-Category Collapse: A2 PUAD (−4.02 pp) vs. Proposed E21 (+0.27 pp Mean / +2.52 pp Pooled)")
    ax.set_ylim(-11.8, 4.2)
    ax.legend(loc="lower left", fontsize=9.5)
    fig.savefig(out_dir / "fig6_individual_vs_combined_collapse.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True, help="Directory containing E01..E22 run folders")
    ap.add_argument("--out-dir", default=None, help="Output directory for PNG plots (default: <runs-dir>/report_plots)")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (runs_dir / "report_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1_a2_a3_sota_comparison(out_dir)
    fig2_phase_progression_ablation(out_dir)
    fig3_roc_curves_comparison(runs_dir, out_dir)
    fig4_training_val_loss_curves(runs_dir, out_dir)
    fig5_pareto_efficiency(out_dir)
    fig6_individual_vs_combined_collapse(out_dir)

    saved = sorted(out_dir.glob("*.png"))
    print(f"Generated {len(saved)} publication plots in {out_dir}:")
    for p in saved:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
