"""
Cross-Dataset Evaluation: Testing Zenodo-Trained Models on the UNB ISCX 2016 Dataset
Location: scripts/evaluate_zenodo_on_iscx.py

This script systematically evaluates:
  1. Level 1: Binary VPN Detection (VPN vs Non-VPN)
     - Accuracy, F1-Score, Performance Matrix (Precision, Recall, Support)
     - Confusion Matrix
     - Top contributing features for VPN and Non-VPN detection
  2. Level 2: Application Category Identification
     - Category Mapping: Chat, FileTransfer, Streaming, VoIP_VideoConf
     - Email reported strictly as an INDEPENDENT test group (not force-mapped)
     - Accuracy, F1-Score, Performance Matrix, Confusion Matrix
     - Distinct Top contributing features per category
  3. Level 3: In-Tunnel Application Detection
     - Analysis of predicted Zenodo apps for each ISCX application
     - Semantic parent app matching metrics (e.g. Facebook, Hangouts)
     - Distinct Top contributing features for each application
"""

import sys
import os
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.inception_time import InceptionTime

# Feature names corresponding to Table III (43 features)
TABLE3_FEATURE_NAMES = [
    # Series 1: Time Delta
    "mu_dt_all", "std_dt_all", "mu_dt_out", "std_dt_out", "mu_dt_in", "std_dt_in",
    "mag_dt", "radius_dt", "cov_dt", "corr_dt",
    # Series 2: Packet Sizes
    "mu_sz_all", "std_sz_all", "mu_sz_out", "std_sz_out",
    "fw_250_pkts", "fw_500_pkts", "fw_750_pkts", "fw_1000_pkts", "fw_1250_pkts", "fw_1500_pkts",
    "mu_sz_in", "std_sz_in",
    "bw_250_pkts", "bw_500_pkts", "bw_750_pkts", "bw_1000_pkts", "bw_1250_pkts", "bw_1500_pkts",
    "mag_sz", "radius_sz", "cov_sz", "corr_sz",
    # Series 3: Accumulated Packet Sizes
    "mu_cum_all", "std_cum_all", "mu_cum_out", "std_cum_out",
    "mu_cum_in", "std_cum_in",
    "mag_cum", "radius_cum", "cov_cum", "corr_cum",
    # Series 4: Additional
    "total_frame_len"
]


def compute_feature_attribution_batch(model: nn.Module, x_norm: np.ndarray, target_classes: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    """
    Computes input gradient-based feature importance for each sample w.r.t its target class.
    Returns: array of shape (N, 43) where each row is the mean attribution across 60 seconds.
    """
    model.eval()
    attributions = []
    num_samples = len(x_norm)

    for i in range(0, num_samples, batch_size):
        xb = torch.from_numpy(x_norm[i : i + batch_size]).to(device).requires_grad_(True)
        tb = target_classes[i : i + batch_size]
        logits = model(xb)
        
        # Gather the logit for the target class of each sample
        target_tensor = torch.from_numpy(tb).to(device)
        gathered_logits = logits.gather(1, target_tensor.unsqueeze(1)).sum()
        
        model.zero_grad()
        gathered_logits.backward()
        
        # Absolute gradient w.r.t input: shape (batch, 43, 60) -> average over 60 seconds -> (batch, 43)
        grads = xb.grad.abs().detach().cpu().numpy()
        feat_imp = np.mean(grads, axis=2)
        attributions.append(feat_imp)

    return np.vstack(attributions)


def print_table(title: str, report_dict: dict, class_names: list):
    print("\n" + "=" * 76)
    print(f"  {title}")
    print("=" * 76)
    print(f"  {'Class':<22} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("  " + "-" * 72)
    for cls in class_names:
        if cls in report_dict:
            metrics = report_dict[cls]
            prec = f"{metrics['precision']*100:.2f}%"
            rec  = f"{metrics['recall']*100:.2f}%"
            f1   = f"{metrics['f1-score']:.4f}"
            supp = f"{int(metrics['support'])}"
            print(f"  {cls:<22} {prec:>10} {rec:>10} {f1:>10} {supp:>10}")
    print("  " + "-" * 72)
    if "macro avg" in report_dict:
        m = report_dict["macro avg"]
        print(f"  {'MACRO AVG':<22} {m['precision']*100:.2f}% {m['recall']*100:.2f}% {m['f1-score']:.4f} {int(m['support']):>10}")
    if "weighted avg" in report_dict:
        w = report_dict["weighted avg"]
        print(f"  {'WEIGHTED AVG':<22} {w['precision']*100:.2f}% {w['recall']*100:.2f}% {w['f1-score']:.4f} {int(w['support']):>10}")
    print("=" * 76)


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ROOT_DIR / "results" / "iscx" / "zenodo_cross_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CROSS-DATASET GENERALIZATION: ZENODO MODELS TESTED ON UNB ISCX 2016")
    print(f"Execution Device : {device}")
    print(f"Output Directory : {output_dir}")
    print("=" * 80)

    # -------------------------------------------------------------
    # 1. LOAD ZENODO NORMALIZATION PARAMETERS & MODELS
    # -------------------------------------------------------------
    print("\n[*] Loading Zenodo normalization parameters and checkpoints...")
    zenodo_norm_path = ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"
    zenodo_stats = np.load(zenodo_norm_path, allow_pickle=True)
    mean_zenodo = zenodo_stats["mean"]  # (1, 43, 1)
    std_zenodo  = zenodo_stats["std"]   # (1, 43, 1)

    bin_classes = ["Non_VPN", "VPN"]
    cat_classes = ["Chat", "FileTransfer", "Streaming", "VoIP_VideoConf"]
    app_classes = sorted(list(set(zenodo_stats["y_app"])))

    # Load Binary Model
    bin_model = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
    bin_model.load_state_dict(torch.load(ROOT_DIR / "results" / "inceptiontime_binary_vpn_model.pt", map_location=device))
    bin_model.to(device).eval()

    # Load Category Model
    cat_model = InceptionTime(in_channels=43, num_classes=len(cat_classes), num_blocks=2, depth_per_block=3, nb_filters=32)
    cat_model.load_state_dict(torch.load(ROOT_DIR / "results" / "inceptiontime_category_model.pt", map_location=device))
    cat_model.to(device).eval()

    # Load App Model
    app_model = InceptionTime(in_channels=43, num_classes=len(app_classes), num_blocks=2, depth_per_block=3, nb_filters=32)
    app_model.load_state_dict(torch.load(ROOT_DIR / "results" / "inceptiontime_app_model.pt", map_location=device))
    app_model.to(device).eval()

    print("[+] All 3 Zenodo models loaded successfully.")

    # -------------------------------------------------------------
    # 2. LOAD UNB ISCX 2016 DATASET (VPN + NonVPN)
    # -------------------------------------------------------------
    print("\n[*] Loading UNB ISCX 2016 feature windows...")
    vpn_data = np.load(ROOT_DIR / "data" / "iscx" / "vpn" / "features.npz", allow_pickle=True)
    nonvpn_data = np.load(ROOT_DIR / "data" / "iscx" / "nonvpn" / "features.npz", allow_pickle=True)

    X_vpn = vpn_data["X"]               # (2835, 43, 60)
    y_app_vpn = vpn_data["y_app"]       # (2835,)
    y_cat_vpn = vpn_data["y_cat"]       # (2835,)
    y_bin_vpn = np.ones(len(X_vpn), dtype=np.int64) # 1 = VPN

    X_nonvpn = nonvpn_data["X"]         # (4342, 43, 60)
    y_app_nonvpn = nonvpn_data["y_app"] # (4342,)
    y_cat_nonvpn = nonvpn_data["y_cat"] # (4342,)
    y_bin_nonvpn = np.zeros(len(X_nonvpn), dtype=np.int64) # 0 = Non_VPN

    # Combine all ISCX data
    X_all = np.vstack([X_vpn, X_nonvpn])
    y_bin_all = np.concatenate([y_bin_vpn, y_bin_nonvpn])
    y_app_all = np.concatenate([y_app_vpn, y_app_nonvpn])
    y_cat_all = np.concatenate([y_cat_vpn, y_cat_nonvpn])

    total_instances = len(X_all)
    print(f"[+] Total ISCX 2016 instances loaded: {total_instances} (VPN: {len(X_vpn)}, Non-VPN: {len(X_nonvpn)})")

    # Normalize ISCX instances using ZENODO training statistics (Zero-leakage out-of-distribution)
    X_norm_all = (X_all - mean_zenodo) / (std_zenodo + 1e-6)

    # =============================================================
    # LEVEL 1: BINARY VPN DETECTION (VPN vs Non-VPN)
    # =============================================================
    print("\n" + "#" * 80)
    print("  LEVEL 1: BINARY VPN DETECTION (ZENODO MODEL TESTED ON ISCX 2016)")
    print("#" * 80)

    with torch.no_grad():
        x_tensor = torch.from_numpy(X_norm_all).to(device)
        logits_bin = []
        for i in range(0, total_instances, 128):
            logits_bin.append(bin_model(x_tensor[i : i + 128]))
        logits_bin = torch.cat(logits_bin, dim=0)
        probs_bin = torch.softmax(logits_bin, dim=1).cpu().numpy()
        preds_bin = np.argmax(probs_bin, axis=1)

    bin_acc = accuracy_score(y_bin_all, preds_bin)
    bin_macro_f1 = f1_score(y_bin_all, preds_bin, average="macro", zero_division=0)
    bin_report = classification_report(y_bin_all, preds_bin, target_names=bin_classes, output_dict=True, zero_division=0)
    bin_cm = confusion_matrix(y_bin_all, preds_bin)

    print_table("BINARY VPN DETECTION — TEST PERFORMANCE (ISCX 2016)", bin_report, bin_classes)
    print(f"  Overall Accuracy : {bin_acc*100:.2f}%")
    print(f"  Macro F1-Score   : {bin_macro_f1:.4f}")
    print("\n  Confusion Matrix [Rows: True (Non_VPN, VPN), Cols: Predicted (Non_VPN, VPN)]:")
    print(f"    [[{bin_cm[0,0]:5d}, {bin_cm[0,1]:5d}],")
    print(f"     [{bin_cm[1,0]:5d}, {bin_cm[1,1]:5d}]]")

    # Feature Importance for Binary VPN vs Non-VPN
    print("\n[*] Computing Feature Attributions for Binary Detection (VPN vs Non-VPN)...")
    # Attributions w.r.t ground truth
    bin_attributions = compute_feature_attribution_batch(bin_model, X_norm_all, y_bin_all, device, batch_size=128)

    # Attribution for VPN instances (class 1)
    vpn_idx = np.where(y_bin_all == 1)[0]
    vpn_mean_att = np.mean(bin_attributions[vpn_idx], axis=0)
    vpn_top_order = np.argsort(vpn_mean_att)[::-1]

    # Attribution for Non-VPN instances (class 0)
    nonvpn_idx = np.where(y_bin_all == 0)[0]
    nonvpn_mean_att = np.mean(bin_attributions[nonvpn_idx], axis=0)
    nonvpn_top_order = np.argsort(nonvpn_mean_att)[::-1]

    print("\n  Top 10 Features Proving VPN Tunneling (VPN Class):")
    total_vpn_imp = np.sum(vpn_mean_att) + 1e-9
    vpn_top_features_list = []
    for rank, idx in enumerate(vpn_top_order[:10], 1):
        pct = (vpn_mean_att[idx] / total_vpn_imp) * 100.0
        fname = TABLE3_FEATURE_NAMES[idx]
        vpn_top_features_list.append({"rank": rank, "feature": fname, "importance_percent": float(pct)})
        print(f"    {rank:2d}. {fname:<18s} : {pct:5.2f}% attribution")

    print("\n  Top 10 Features Proving Direct Traffic (Non-VPN Class):")
    total_nonvpn_imp = np.sum(nonvpn_mean_att) + 1e-9
    nonvpn_top_features_list = []
    for rank, idx in enumerate(nonvpn_top_order[:10], 1):
        pct = (nonvpn_mean_att[idx] / total_nonvpn_imp) * 100.0
        fname = TABLE3_FEATURE_NAMES[idx]
        nonvpn_top_features_list.append({"rank": rank, "feature": fname, "importance_percent": float(pct)})
        print(f"    {rank:2d}. {fname:<18s} : {pct:5.2f}% attribution")

    # =============================================================
    # LEVEL 2: APPLICATION CATEGORY IDENTIFICATION
    # =============================================================
    print("\n" + "#" * 80)
    print("  LEVEL 2: APPLICATION CATEGORY IDENTIFICATION (SEMANTIC MAPPING)")
    print("#" * 80)

    # Mapping ISCX category names -> Zenodo category names:
    # Chat -> Chat
    # FileTransfer -> FileTransfer
    # Video -> Streaming
    # VoIP -> VoIP_VideoConf
    # Email -> Kept strictly INDEPENDENT
    CATEGORY_MAPPING = {
        "Chat": "Chat",
        "FileTransfer": "FileTransfer",
        "Video": "Streaming",
        "VoIP": "VoIP_VideoConf"
    }

    cat_to_id = {c: i for i, c in enumerate(cat_classes)}

    # Filter mapped instances vs email instances
    mapped_mask = np.array([cat in CATEGORY_MAPPING for cat in y_cat_all])
    email_mask  = np.array([cat == "Email" for cat in y_cat_all])

    X_cat_mapped = X_norm_all[mapped_mask]
    y_cat_true_mapped_names = np.array([CATEGORY_MAPPING[cat] for cat in y_cat_all[mapped_mask]])
    y_cat_true_mapped_ids = np.array([cat_to_id[c] for c in y_cat_true_mapped_names])

    # Category model evaluation on mapped traffic
    with torch.no_grad():
        x_cat_tensor = torch.from_numpy(X_cat_mapped).to(device)
        logits_cat = []
        for i in range(0, len(X_cat_mapped), 128):
            logits_cat.append(cat_model(x_cat_tensor[i : i + 128]))
        logits_cat = torch.cat(logits_cat, dim=0)
        probs_cat = torch.softmax(logits_cat, dim=1).cpu().numpy()
        preds_cat = np.argmax(probs_cat, axis=1)

    cat_acc = accuracy_score(y_cat_true_mapped_ids, preds_cat)
    cat_macro_f1 = f1_score(y_cat_true_mapped_ids, preds_cat, average="macro", zero_division=0)
    cat_report = classification_report(y_cat_true_mapped_ids, preds_cat, target_names=cat_classes, output_dict=True, zero_division=0)
    cat_cm = confusion_matrix(y_cat_true_mapped_ids, preds_cat).tolist()

    print_table("APPLICATION CATEGORY DETECTION — PERFORMANCE MATRIX (Mapped ISCX)", cat_report, cat_classes)
    print(f"  Category Overall Accuracy : {cat_acc*100:.2f}%")
    print(f"  Category Macro F1-Score   : {cat_macro_f1:.4f}")

    print("\n  Category Confusion Matrix:")
    print(f"    {'Predicted ->':<15} {'Chat':>10} {'FileTransfer':>12} {'Streaming':>10} {'VoIP_Video':>12}")
    for i, row_name in enumerate(cat_classes):
        row_str = " ".join([f"{cat_cm[i][j]:10d}" if j!=1 and j!=3 else f"{cat_cm[i][j]:12d}" for j in range(len(cat_classes))])
        print(f"    {row_name:<15} {row_str}")

    # Distinct Top Features per Category
    print("\n[*] Computing Distinct Feature Attributions for Each Category...")
    cat_attributions = compute_feature_attribution_batch(cat_model, X_cat_mapped, y_cat_true_mapped_ids, device, batch_size=128)

    category_top_features = {}
    for cat_name, cat_id in cat_to_id.items():
        idxs = np.where(y_cat_true_mapped_ids == cat_id)[0]
        if len(idxs) > 0:
            mean_att = np.mean(cat_attributions[idxs], axis=0)
            order = np.argsort(mean_att)[::-1]
            tot_imp = np.sum(mean_att) + 1e-9
            top_list = []
            print(f"\n  Top 5 Features Defining Category: [{cat_name}] ({len(idxs)} samples):")
            for rank, idx in enumerate(order[:5], 1):
                pct = (mean_att[idx] / tot_imp) * 100.0
                fname = TABLE3_FEATURE_NAMES[idx]
                top_list.append({"rank": rank, "feature": fname, "importance_percent": float(pct)})
                print(f"    {rank}. {fname:<18s} : {pct:5.2f}% attribution")
            category_top_features[cat_name] = top_list

    # INDEPENDENT TEST GROUP: EMAIL
    print("\n" + "-" * 76)
    print("  INDEPENDENT TEST GROUP: EMAIL TRAFFIC CLASSIFICATION (NOT MAPPED)")
    print("-" * 76)
    X_email = X_norm_all[email_mask]
    print(f"  Total Email instances: {len(X_email)} windows (VPN Email: {np.sum((y_cat_all=='Email') & (y_bin_all==1))}, Non-VPN Email: {np.sum((y_cat_all=='Email') & (y_bin_all==0))})")

    with torch.no_grad():
        x_email_tensor = torch.from_numpy(X_email).to(device)
        logits_email = []
        for i in range(0, len(X_email), 128):
            logits_email.append(cat_model(x_email_tensor[i : i + 128]))
        logits_email = torch.cat(logits_email, dim=0)
        probs_email = torch.softmax(logits_email, dim=1).cpu().numpy()
        preds_email = np.argmax(probs_email, axis=1)

    email_pred_counts = pd.Series([cat_classes[p] for p in preds_email]).value_counts()
    print("  How Zenodo Category Model Categorizes Email Traffic:")
    email_distribution_dict = {}
    for cat_name, cnt in email_pred_counts.items():
        pct = (cnt / len(X_email)) * 100.0
        email_distribution_dict[cat_name] = {"count": int(cnt), "percent": float(pct)}
        print(f"    {cat_name:<18s} : {cnt:4d} windows ({pct:5.2f}%)")

    # =============================================================
    # LEVEL 3: IN-TUNNEL APPLICATION DETECTION & CROSS-APP ANALYSIS
    # =============================================================
    print("\n" + "#" * 80)
    print("  LEVEL 3: APPLICATION IDENTIFICATION & PER-APPLICATION TOP FEATURES")
    print("#" * 80)

    # Run Zenodo 17-app model across all ISCX windows
    with torch.no_grad():
        logits_app = []
        for i in range(0, total_instances, 128):
            logits_app.append(app_model(x_tensor[i : i + 128]))
        logits_app = torch.cat(logits_app, dim=0)
        probs_app = torch.softmax(logits_app, dim=1).cpu().numpy()
        preds_app = np.argmax(probs_app, axis=1)
        pred_app_names = np.array([app_classes[p] for p in preds_app])

    unique_iscx_apps = sorted(list(set(y_app_all)))

    # Compute App-level feature attributions
    print("\n[*] Computing Distinct Feature Attributions for Each ISCX Application...")
    app_attributions = compute_feature_attribution_batch(app_model, X_norm_all, preds_app, device, batch_size=128)

    per_app_results = {}
    print("\n  ISCX Application -> Predicted Zenodo App Distribution & Top Contributing Features:\n")

    # Mapping of ISCX app -> Parent Zenodo app family (where applicable)
    SEMANTIC_APP_MAPPING = {
        "Facebook_Chat":  "Facebook",
        "Facebook_Audio": "Facebook",
        "Facebook_Video": "Facebook",
        "Hangouts_Chat":  "GoogleHangouts",
        "Hangouts_Audio": "GoogleHangouts"
    }

    semantic_y_true = []
    semantic_y_pred = []

    for iscx_app in unique_iscx_apps:
        idxs = np.where(y_app_all == iscx_app)[0]
        cnt = len(idxs)
        app_preds_subset = pred_app_names[idxs]
        dist = pd.Series(app_preds_subset).value_counts()
        top_pred_app = dist.index[0]
        top_pred_pct = (dist.iloc[0] / cnt) * 100.0

        # Top features for this specific application
        mean_app_att = np.mean(app_attributions[idxs], axis=0)
        top_order = np.argsort(mean_app_att)[::-1]
        tot_imp = np.sum(mean_app_att) + 1e-9

        top_feats = []
        for rank, f_idx in enumerate(top_order[:5], 1):
            pct = (mean_app_att[f_idx] / tot_imp) * 100.0
            top_feats.append({"rank": rank, "feature": TABLE3_FEATURE_NAMES[f_idx], "importance_percent": float(pct)})

        per_app_results[str(iscx_app)] = {
            "instances": int(cnt),
            "dominant_predicted_zenodo_app": top_pred_app,
            "dominant_percent": float(top_pred_pct),
            "distribution": dist.to_dict(),
            "top_features": top_feats
        }

        print(f"  [{iscx_app}] ({cnt} windows):")
        print(f"    Dominant Zenodo App : {top_pred_app} ({top_pred_pct:.1f}%)")
        print(f"    Top Contributing Features:")
        for tf in top_feats[:3]:
            print(f"      * {tf['feature']:<16s} ({tf['importance_percent']:.1f}% attribution)")
        print()

        # Track semantic matching if app belongs to same parent platform
        if iscx_app in SEMANTIC_APP_MAPPING:
            parent = SEMANTIC_APP_MAPPING[iscx_app]
            for p in app_preds_subset:
                semantic_y_true.append(1)
                semantic_y_pred.append(1 if p.lower() == parent.lower() else 0)

    # Semantic Parent Application Accuracy
    if len(semantic_y_true) > 0:
        parent_acc = accuracy_score(semantic_y_true, semantic_y_pred) * 100.0
        parent_prec = precision_score(semantic_y_true, semantic_y_pred, zero_division=0) * 100.0
        parent_rec = recall_score(semantic_y_true, semantic_y_pred, zero_division=0) * 100.0
        parent_f1 = f1_score(semantic_y_true, semantic_y_pred, zero_division=0)
        print("  " + "-" * 72)
        print(f"  SEMANTIC PARENT APP ACCURACY (Facebook & GoogleHangouts):")
        print(f"    Accuracy  : {parent_acc:.2f}% ({sum(semantic_y_pred)} / {len(semantic_y_true)} windows matched parent)")
        print(f"    Precision : {parent_prec:.2f}%")
        print(f"    Recall    : {parent_rec:.2f}%")
        print(f"    F1-Score  : {parent_f1:.4f}")
        print("  " + "-" * 72)

    # -------------------------------------------------------------
    # 4. SAVE COMPREHENSIVE STRUCTURED REPORT
    # -------------------------------------------------------------
    elapsed = time.time() - t_start
    final_report = {
        "experiment": "Cross-Dataset Generalization: Zenodo Models on UNB ISCX 2016",
        "timestamp_seconds": elapsed,
        "test_instances_total": total_instances,
        "level_1_binary_vpn": {
            "accuracy": float(bin_acc),
            "macro_f1": float(bin_macro_f1),
            "detailed_report": bin_report,
            "confusion_matrix": bin_cm.tolist(),
            "top_vpn_features": vpn_top_features_list,
            "top_nonvpn_features": nonvpn_top_features_list
        },
        "level_2_category_detection": {
            "mapped_accuracy": float(cat_acc),
            "mapped_macro_f1": float(cat_macro_f1),
            "detailed_report": cat_report,
            "confusion_matrix": cat_cm,
            "per_category_top_features": category_top_features,
            "independent_email_group": {
                "total_instances": len(X_email),
                "distribution": email_distribution_dict
            }
        },
        "level_3_application_detection": {
            "per_iscx_application": per_app_results,
            "semantic_parent_performance": {
                "accuracy": float(parent_acc) if len(semantic_y_true)>0 else None,
                "precision": float(parent_prec) if len(semantic_y_true)>0 else None,
                "recall": float(parent_rec) if len(semantic_y_true)>0 else None,
                "f1_score": float(parent_f1) if len(semantic_y_true)>0 else None
            }
        }
    }

    report_path = output_dir / "zenodo_on_iscx_full_report.json"
    with open(report_path, "w") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 80)
    print(f"  EVALUATION COMPLETE IN {elapsed:.1f}s")
    print(f"  Full JSON Report Saved to: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
