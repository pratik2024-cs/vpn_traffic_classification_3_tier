"""
Visualization Generator for Cross-Dataset Generalization Experiment
Location: scripts/plot_cross_evaluation_charts.py

Reads: results/iscx/zenodo_cross_evaluation/zenodo_on_iscx_full_report.json
Outputs:
  - binary_confusion_matrix.png
  - category_confusion_matrix.png
  - binary_top_features.png
  - category_top_features.png
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_FILE = ROOT_DIR / "results" / "iscx" / "zenodo_cross_evaluation" / "zenodo_on_iscx_full_report.json"
OUT_DIR = ROOT_DIR / "results" / "iscx" / "zenodo_cross_evaluation"


def main():
    if not REPORT_FILE.exists():
        print(f"[!] Report file not found at: {REPORT_FILE}")
        return

    with open(REPORT_FILE, "r") as f:
        data = json.load(f)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    # ---------------------------------------------------------
    # 1. Binary Confusion Matrix Heatmap
    # ---------------------------------------------------------
    bin_cm = np.array(data["level_1_binary_vpn"]["confusion_matrix"])
    bin_classes = ["Non_VPN", "VPN"]

    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        bin_cm, annot=True, fmt="d", cmap="Blues", cbar=True,
        xticklabels=bin_classes, yticklabels=bin_classes, ax=ax,
        annot_kws={"size": 13, "weight": "bold"}
    )
    ax.set_title("Binary VPN Detection — Confusion Matrix\n(Zenodo Model on ISCX 2016)", fontsize=12, pad=12, weight="bold")
    ax.set_xlabel("Predicted Class", labelpad=8, weight="bold")
    ax.set_ylabel("True Class", labelpad=8, weight="bold")
    plt.tight_layout()
    bin_cm_path = OUT_DIR / "binary_confusion_matrix.png"
    plt.savefig(bin_cm_path)
    plt.close()
    print(f"[+] Saved: {bin_cm_path.name}")

    # ---------------------------------------------------------
    # 2. Category Confusion Matrix Heatmap
    # ---------------------------------------------------------
    cat_cm = np.array(data["level_2_category_detection"]["confusion_matrix"])
    cat_classes = ["Chat", "FileTransfer", "Streaming", "VoIP_VideoConf"]

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    sns.heatmap(
        cat_cm, annot=True, fmt="d", cmap="Purples", cbar=True,
        xticklabels=cat_classes, yticklabels=cat_classes, ax=ax,
        annot_kws={"size": 11, "weight": "bold"}
    )
    ax.set_title("Application Category Identification — Confusion Matrix\n(Zenodo Model on Mapped ISCX 2016)", fontsize=12, pad=12, weight="bold")
    ax.set_xlabel("Predicted Category", labelpad=8, weight="bold")
    ax.set_ylabel("True Category", labelpad=8, weight="bold")
    plt.tight_layout()
    cat_cm_path = OUT_DIR / "category_confusion_matrix.png"
    plt.savefig(cat_cm_path)
    plt.close()
    print(f"[+] Saved: {cat_cm_path.name}")

    # ---------------------------------------------------------
    # 3. Top Features: VPN vs Non-VPN (Horizontal Bar Chart)
    # ---------------------------------------------------------
    vpn_feats = data["level_1_binary_vpn"]["top_vpn_features"][:10]
    nonvpn_feats = data["level_1_binary_vpn"]["top_nonvpn_features"][:10]

    v_names = [f["feature"] for f in vpn_feats][::-1]
    v_pcts = [f["importance_percent"] for f in vpn_feats][::-1]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    bars = ax.barh(v_names, v_pcts, color="#1f77b4", edgecolor="black", alpha=0.85)
    ax.set_xlabel("Attribution Importance (%)", weight="bold")
    ax.set_title("Top 10 Features Driving VPN Tunnel Detection\n(Cross-Dataset Attribution on ISCX 2016)", weight="bold", fontsize=12, pad=12)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.1, bar.get_y() + bar.get_height()/2, f"{w:.2f}%", va="center", ha="left", fontsize=9, weight="bold")
    ax.set_xlim(0, max(v_pcts) * 1.2)
    plt.tight_layout()
    bin_feat_path = OUT_DIR / "binary_top_features.png"
    plt.savefig(bin_feat_path)
    plt.close()
    print(f"[+] Saved: {bin_feat_path.name}")

    # ---------------------------------------------------------
    # 4. Distinct Top Features per Category (Grouped Subplots)
    # ---------------------------------------------------------
    cat_feats = data["level_2_category_detection"]["per_category_top_features"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    axes = axes.flatten()
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    for i, (cat_name, feats) in enumerate(cat_feats.items()):
        ax = axes[i]
        top5 = feats[:5]
        names = [f["feature"] for f in top5][::-1]
        pcts = [f["importance_percent"] for f in top5][::-1]
        bars = ax.barh(names, pcts, color=colors[i % len(colors)], edgecolor="black", alpha=0.85)
        ax.set_title(f"Category: {cat_name}", weight="bold", fontsize=11)
        ax.set_xlabel("Attribution (%)", fontsize=9)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.08, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", ha="left", fontsize=8, weight="bold")
        ax.set_xlim(0, max(pcts) * 1.25)

    plt.suptitle("Distinct Top-5 Contributing Features for Each Application Category", weight="bold", fontsize=14, y=0.99)
    plt.tight_layout()
    cat_feat_path = OUT_DIR / "category_top_features.png"
    plt.savefig(cat_feat_path)
    plt.close()
    print(f"[+] Saved: {cat_feat_path.name}")

    print("\n[+] All cross-evaluation charts generated successfully.")


if __name__ == "__main__":
    main()
