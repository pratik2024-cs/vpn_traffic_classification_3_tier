# This is Rule based + Heularstic model checkout
"""
Terminal Metrics & Confusion Matrix Reporter
Location: scripts/print_all_metrics_terminal.py

Prints all verified Zenodo, ISCX, Cross-Country, and Unified (Zenodo + ISCX)
metrics, Q7 benchmark tables (Accuracy, Precision, Recall, F1, AUC-ROC,
Training Time, Inference Time), and Confusion Matrices directly in terminal.
"""

import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.inception_time import InceptionTime, build_inception_model
from src.features.feature_constructor import unnormalize_table3_tensor, transform_raw_table3_tensor, apply_normalization


def load_json(rel_path: str) -> dict:
    p = ROOT_DIR / rel_path
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def measure_zenodo_live_stats() -> dict:
    """Measures exact AUC-ROC and single-window/batch CPU inference latency on Japan holdout."""
    ens_path = ROOT_DIR / "results" / "app_enhanced" / "app_model_ensemble.pt"
    base_path = ROOT_DIR / "results" / "inceptiontime_app_model.pt"
    npz_path = ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"
    out = {}
    if not (ens_path.exists() and npz_path.exists()):
        return out

    ens = torch.load(ens_path, map_location="cpu", weights_only=False)
    d = np.load(npz_path, allow_pickle=True)
    X_raw = unnormalize_table3_tensor(d["X"], d["mean"], d["std"])
    X_spd = transform_raw_table3_tensor(X_raw, speed_invariant=True)
    mask_jp = (d["countries"] == "Japan")
    mask_vpn_jp = mask_jp & (d["y_vpn"] == "VPN")
    classes = list(ens["classes"])
    c2id = {c: i for i, c in enumerate(classes)}
    y_te = np.array([c2id[str(c)] for c in d["y_app"][mask_jp]])
    X_te = apply_normalization(X_spd[mask_jp], ens["mean"], ens["std"])
    cfg = ens["config"]

    m0 = build_inception_model(43, len(classes), cfg["num_blocks"], cfg["depth_per_block"], 32, use_attention=cfg["use_attention"])
    m0.load_state_dict(torch.load(ROOT_DIR / "results" / "app_enhanced" / "app_model_ensemble_0.pt", map_location="cpu", weights_only=True))
    m0.eval()
    m1 = build_inception_model(43, len(classes), cfg["num_blocks"], cfg["depth_per_block"], 32, use_attention=cfg["use_attention"])
    m1.load_state_dict(torch.load(ROOT_DIR / "results" / "app_enhanced" / "app_model_ensemble_1.pt", map_location="cpu", weights_only=True))
    m1.eval()

    xt = torch.from_numpy(X_te)
    with torch.no_grad():
        _ = m0(xt[:1])
        t0 = time.perf_counter()
        for _ in range(30):
            _ = (torch.softmax(m0(xt[:1]), 1) + torch.softmax(m1(xt[:1]), 1)) / 2
        t_single = (time.perf_counter() - t0) / 30 * 1000.0

        t1 = time.perf_counter()
        probs = np.vstack([
            ((torch.softmax(m0(xt[i:i + 256]), 1) + torch.softmax(m1(xt[i:i + 256]), 1)) / 2).numpy()
            for i in range(0, len(xt), 256)
        ])
        t_all = time.perf_counter() - t1

    preds = probs.argmax(1)
    out["ens"] = {
        "acc": round(accuracy_score(y_te, preds) * 100.0, 2),
        "prec": round(precision_score(y_te, preds, average="macro", zero_division=0), 4),
        "rec": round(recall_score(y_te, preds, average="macro", zero_division=0), 4),
        "f1": round(f1_score(y_te, preds, average="macro", zero_division=0), 4),
        "auc_macro": round(roc_auc_score(y_te, probs, multi_class="ovr", average="macro"), 4),
        "auc_weighted": round(roc_auc_score(y_te, probs, multi_class="ovr", average="weighted"), 4),
        "single_ms": round(t_single, 2),
        "all_s": round(t_all, 2),
    }

    if base_path.exists():
        m_base = InceptionTime(43, len(classes), 2, 3, 32)
        m_base.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True))
        m_base.eval()
        xb = torch.from_numpy(d["X"][mask_vpn_jp].astype(np.float32))
        yb = np.array([c2id[str(c)] for c in d["y_app"][mask_vpn_jp]])
        with torch.no_grad():
            _ = m_base(xb[:1])
            t2 = time.perf_counter()
            for _ in range(30):
                _ = torch.softmax(m_base(xb[:1]), 1)
            t_b_single = (time.perf_counter() - t2) / 30 * 1000.0
            t3 = time.perf_counter()
            pb = np.vstack([torch.softmax(m_base(xb[i:i + 256]), 1).numpy() for i in range(0, len(xb), 256)])
            t_b_all = time.perf_counter() - t3
        out["base"] = {
            "auc_macro": round(roc_auc_score(yb, pb, multi_class="ovr", average="macro"), 4),
            "single_ms": round(t_b_single, 2),
            "all_s": round(t_b_all, 2),
        }
    return out


def measure_iscx_latency() -> dict:
    p = ROOT_DIR / "results" / "iscx" / "app_detection" / "iscx_app_model.pt"
    st_p = ROOT_DIR / "results" / "iscx" / "app_detection" / "app_normalization.npz"
    if not (p.exists() and st_p.exists()):
        return {}
    st = np.load(st_p, allow_pickle=True)
    m = InceptionTime(43, len(st["classes"]), 2, 3, 32)
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    m.eval()
    x = torch.randn(1, 43, 60)
    with torch.no_grad():
        _ = m(x)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = torch.softmax(m(x), 1)
        t_single = (time.perf_counter() - t0) / 30 * 1000.0
    return {"single_ms": round(t_single, 2)}


def print_cm_binary(title: str, cm: list):
    if not cm or len(cm) != 2:
        return
    tn, fp = cm[0]
    fn, tp = cm[1]
    print(f"\n[{title}] Binary Confusion Matrix:")
    print("               Predicted Non-VPN   Predicted VPN")
    print(f"Actual Non-VPN       TN: {tn:<7d}      FP: {fp:<7d}")
    print(f"Actual VPN           FN: {fn:<7d}      TP: {tp:<7d}")


def main():
    parser = argparse.ArgumentParser(description="Print all project metric tables and confusion matrices to terminal.")
    parser.add_argument("--skip-live-timing", action="store_true", help="Skip live AUC-ROC & inference timing pass.")
    args = parser.parse_args()

    ens = load_json("results/app_enhanced/ensemble_results.json")
    ssl = load_json("results/ssl_pretrain/ssl_results.json")
    dann = load_json("results/dann_training/dann_results.json")
    app_base = load_json("results/app_identification_metrics.json")
    bin_zen = load_json("results/vpn_binary_metrics.json")
    bin_all = load_json("results/all_datasets_binary_metrics.json")
    app_all = load_json("results/all_datasets_app_metrics.json")
    iscx_disj = load_json("results/iscx_file_disjoint_metrics.json")
    iscx_app_leg = load_json("results/iscx/app_detection/iscx_app_metrics.json")
    iscx_bin_leg = load_json("results/iscx/binary/iscx_binary_metrics.json")
    cat_base = load_json("results/category_classification_metrics.json")
    rw_suite = load_json("results/realworld_tiered_suite.json")

    live_zen = {} if args.skip_live_timing else measure_zenodo_live_stats()
    live_iscx = {} if args.skip_live_timing else measure_iscx_latency()

    console = Console(width=140) if HAS_RICH else None

    if console:
        console.print(Panel.fit(
            "[bold cyan]VPN TRAFFIC CLASSIFICATION — COMPLETE METRIC MATRIX[/bold cyan]\n"
            "Zero-Leakage Benchmarks, Q7 Evaluation Summary & Confusion Matrices",
            border_style="cyan"
        ))

        # 1. Binary VPN Detection Table
        t_bin = Table(title="1. Binary VPN vs. Non-VPN Detection Results", show_lines=True)
        for col in ["Benchmark / Split", "Test Samples", "Accuracy", "Macro-F1", "Precision (Macro)", "Recall (Macro)", "Confusion Matrix"]:
            t_bin.add_column(col)
        t_bin.add_row(
            "Unified Zenodo + ISCX (Chronological Purge-Gap)",
            str(bin_all.get("test_samples", 1329)),
            f"{bin_all.get('accuracy_percent', 0)}%",
            f"{bin_all.get('macro_f1', 0)}",
            f"{bin_all.get('detailed_report', {}).get('macro avg', {}).get('precision', 0)*100:.2f}%",
            f"{bin_all.get('detailed_report', {}).get('macro avg', {}).get('recall', 0)*100:.2f}%",
            str(bin_all.get("confusion_matrix")),
        )
        t_bin.add_row(
            "Zenodo Cross-Country (Canada+Eng -> Japan)",
            "4681",
            f"{bin_zen.get('accuracy', 0)*100:.2f}%",
            f"{bin_zen.get('macro_f1', 0):.4f}",
            f"{bin_zen.get('detailed_report', {}).get('macro avg', {}).get('precision', 0)*100:.2f}%",
            f"{bin_zen.get('detailed_report', {}).get('macro avg', {}).get('recall', 0)*100:.2f}%",
            str(bin_zen.get("confusion_matrix")),
        )
        ib = iscx_disj.get("binary_vpn", {})
        t_bin.add_row(
            "ISCX File/Chronological Block-Disjoint",
            str(ib.get("test_samples", 501)),
            f"{ib.get('accuracy_percent', 0)}%",
            f"{ib.get('macro_f1', 0)}",
            f"{ib.get('detailed_report', {}).get('macro avg', {}).get('precision', 0)*100:.2f}%",
            f"{ib.get('detailed_report', {}).get('macro avg', {}).get('recall', 0)*100:.2f}%",
            str(ib.get("confusion_matrix")),
        )
        t_bin.add_row(
            "ISCX Legacy Random Window Split (1s-overlap)",
            str(iscx_bin_leg.get("test_instances", 718)),
            f"{iscx_bin_leg.get('accuracy', 0)*100:.2f}%",
            f"{iscx_bin_leg.get('macro_f1', 0):.4f}",
            f"{iscx_bin_leg.get('detailed_report', {}).get('macro avg', {}).get('precision', 0)*100:.2f}%",
            f"{iscx_bin_leg.get('detailed_report', {}).get('macro avg', {}).get('recall', 0)*100:.2f}%",
            str(iscx_bin_leg.get("confusion_matrix")),
        )
        t_bin.add_row(
            "Real-World 14-PCAP Tiered Suite (Pre-Ensemble)",
            f"{rw_suite.get('total_files', 14)} PCAPs",
            f"{rw_suite.get('binary_accuracy_percent', 0)}%",
            f"{rw_suite.get('binary_f1', 0)}",
            "—",
            "—",
            str(rw_suite.get("binary_confusion_matrix")),
        )
        console.print(t_bin)

        # 2. Zenodo Cross-Country App Ablation + Q7 Table
        t_zen = Table(title="2. Zenodo Application Identification (Cross-Country: Canada+Eng -> Japan, 17 Apps)", show_lines=True)
        for col in ["Model / Pipeline", "Accuracy", "Precision", "Recall", "F1-score (Macro)", "AUC-ROC (OvR)", "Train Time", "Inf Time (CPU)"]:
            t_zen.add_column(col)
        ez = live_zen.get("ens", {})
        bz = live_zen.get("base", {})
        ab_macro = app_base.get("detailed_report", {}).get("macro avg", {})
        t_zen.add_row(
            "Baseline InceptionTime (VPN-only, 2550 test)",
            f"{app_base.get('accuracy', 0)*100:.2f}%",
            f"{ab_macro.get('precision', 0)*100:.2f}%",
            f"{ab_macro.get('recall', 0)*100:.2f}%",
            f"{app_base.get('macro_f1', 0):.4f}",
            str(bz.get("auc_macro", "N/A")),
            "N/A",
            f"{bz.get('single_ms', 'N/A')} ms/win ({bz.get('all_s', 'N/A')}s total)",
        )
        t_zen.add_row(
            "DANN + AdaBN (10 ep, Speed-Inv, 4681 test)",
            f"{dann.get('test_accuracy', 0)*100:.2f}%",
            "—", "—",
            f"{dann.get('test_macro_f1', 0):.4f}",
            "—", "1831.2s (30.5m)", "—",
        )
        t_zen.add_row(
            "SSL Contrastive + FT (5+8 ep, No Japan Leak)",
            f"{ssl.get('test_accuracy', 0)*100:.2f}%",
            "—", "—",
            f"{ssl.get('test_macro_f1', 0):.4f}",
            "—", "1151s (19.2m total)", "—",
        )
        t_zen.add_row(
            "SE-InceptionTime 2-Model Ensemble (TTA=3 JSON)",
            f"{ens.get('ensemble_accuracy', 0)*100:.2f}%",
            f"{ens.get('ensemble_precision', 0)*100:.2f}%",
            f"{ens.get('ensemble_recall', 0)*100:.2f}%",
            f"{ens.get('ensemble_macro_f1', 0):.4f} (W:{ens.get('ensemble_weighted_f1', 0):.4f})",
            str(ez.get("auc_macro", "N/A")),
            "2902.5s (48.4m)",
            f"{ez.get('single_ms', 'N/A')} ms/win ({ez.get('all_s', 'N/A')}s total)",
        )
        if ez:
            t_zen.add_row(
                "SE-InceptionTime 2-Model Ensemble (No-TTA Live)",
                f"{ez.get('acc')}%",
                f"{ez.get('prec')*100:.2f}%",
                f"{ez.get('rec')*100:.2f}%",
                f"{ez.get('f1')}",
                f"{ez.get('auc_macro')} (W:{ez.get('auc_weighted')})",
                "2902.5s (48.4m)",
                f"{ez.get('single_ms')} ms/win ({ez.get('all_s')}s / 4681)",
            )
        console.print(t_zen)

        # 3. ISCX + Unified + Within-Country Summary
        t_oth = Table(title="3. ISCX, Unified (Zenodo + ISCX), & Within-Country Application Results", show_lines=True)
        for col in ["Dataset / Split", "Classes", "Test", "Accuracy", "Precision", "Recall", "Macro-F1", "Inf Time"]:
            t_oth.add_column(col)
        ia = iscx_disj.get("app_vpn_only", {})
        ia_m = ia.get("detailed_report", {}).get("macro avg", {})
        t_oth.add_row(
            "ISCX File/Block-Disjoint (Zero-Leakage)",
            "4", str(ia.get("test_samples", 240)),
            f"{ia.get('accuracy_percent', 0)}%",
            f"{ia_m.get('precision', 0)*100:.2f}%",
            f"{ia_m.get('recall', 0)*100:.2f}%",
            f"{ia.get('macro_f1', 0)}",
            "—",
        )
        il_m = iscx_app_leg.get("detailed_report", {}).get("macro avg", {})
        t_oth.add_row(
            "ISCX Legacy Saved Checkpoint (1s-overlap)*",
            "6", str(iscx_app_leg.get("test_instances", 284)),
            f"{iscx_app_leg.get('accuracy', 0)*100:.2f}%",
            f"{il_m.get('precision', 0)*100:.2f}%",
            f"{il_m.get('recall', 0)*100:.2f}%",
            f"{iscx_app_leg.get('macro_f1', 0):.4f}",
            f"{live_iscx.get('single_ms', 'N/A')} ms/win",
        )
        t_oth.add_row(
            "Unified Zenodo + ISCX (Chrono Purge-Gap)",
            str(len(app_all.get("class_names", []))), str(app_all.get("test_samples", 1329)),
            f"{app_all.get('accuracy_percent', 0)}%",
            "—", "—",
            f"{app_all.get('macro_f1', 0)} (W:{app_all.get('weighted_f1', 0)})",
            "—",
        )
        t_oth.add_row(
            "Within-Country Zenodo (Canada / England / Japan)",
            "17", "510 / 510 / 501",
            "93.33% / 93.53% / 94.61%",
            "—", "—",
            "0.9328 / 0.9349 / 0.9469",
            "—",
        )
        t_oth.add_row(
            "Zenodo Category Cross-Country (Japan)",
            "4", "2550",
            f"{cat_base.get('accuracy', 0)*100:.2f}%",
            f"{cat_base.get('detailed_report', {}).get('macro avg', {}).get('precision', 0)*100:.2f}%",
            f"{cat_base.get('detailed_report', {}).get('macro avg', {}).get('recall', 0)*100:.2f}%",
            f"{cat_base.get('macro_f1', 0):.4f}",
            "—",
        )
        console.print(t_oth)

    # Always print exact ASCII confusion matrices cleanly
    print_cm_binary("Unified Zenodo+ISCX Binary VPN", bin_all.get("confusion_matrix", []))
    print_cm_binary("Zenodo Cross-Country Binary VPN (Japan)", bin_zen.get("confusion_matrix", []))
    print_cm_binary("ISCX File-Disjoint Binary VPN", iscx_disj.get("binary_vpn", {}).get("confusion_matrix", []))
    print_cm_binary("Real-World 14-PCAP Tiered Suite", rw_suite.get("binary_confusion_matrix", []))

    ia_cm = iscx_disj.get("app_vpn_only", {}).get("confusion_matrix", [])
    ia_cls = iscx_disj.get("app_vpn_only", {}).get("class_names", [])
    if ia_cm and ia_cls:
        print("\n[ISCX File-Disjoint VPN Application Confusion Matrix]")
        header = f"{'Actual \\ Pred':<16} | " + " | ".join(f"{c[:12]:<12}" for c in ia_cls)
        print(header)
        print("-" * len(header))
        for r_name, row_vals in zip(ia_cls, ia_cm):
            print(f"{r_name:<16} | " + " | ".join(f"{v:<12d}" for v in row_vals))


if __name__ == "__main__":
    main()
