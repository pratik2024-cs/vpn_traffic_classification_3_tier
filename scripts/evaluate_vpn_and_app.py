"""
Dual Evaluation Pipeline: Application Identification & Explainable VPN Tunnel Detection
Location: scripts/evaluate_vpn_and_app.py

Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Evaluates:
1. Application Identification (17 classes) + Accuracy against Ground Truth
2. Binary VPN Detection (VPN vs Non-VPN)
3. 1D-CAM Explainability on WHY the flow is detected as VPN (Feature Attributions & Temporal Heatmaps)
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.explainability.cam_explainer import InceptionTimeExplainer


def evaluate_capture(pcap_path: str, ground_truth_app: str = "Youtube", output_dir: str = None, model_suite: str = "zenodo"):
    pcap = Path(pcap_path)
    if not pcap.exists():
        print(f"[!] Error: File not found at {pcap_path}")
        return

    out_path = Path(output_dir) if output_dir else ROOT_DIR / "results" / "external_eval"
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"DUAL EVALUATION: APPLICATION CLASSIFICATION & EXPLAINABLE VPN DETECTION")
    print(f"Target PCAP  : {pcap.name} ({pcap.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Model Suite  : {model_suite.upper()}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Execution Device: {device}")

    # Stage 1: Load Normalization Stats based on Model Suite
    print(f"\n[*] Loading {model_suite.upper()} dataset normalization parameters...")
    if model_suite.lower() == "iscx":
        stats_path = ROOT_DIR / "results" / "iscx" / "binary" / "binary_normalization.npz"
        stats_data = np.load(stats_path, allow_pickle=True)
        mean_vals = stats_data["mean"]
        std_vals = stats_data["std"]

        app_stats_path = ROOT_DIR / "results" / "iscx" / "app_detection" / "app_normalization.npz"
        app_stats_data = np.load(app_stats_path, allow_pickle=True)
        mean_app = app_stats_data["mean"]
        std_app = app_stats_data["std"]
        app_classes = list(app_stats_data["classes"])
        bin_model_ckpt = ROOT_DIR / "results" / "iscx" / "binary" / "iscx_binary_vpn_model.pt"
        app_model_ckpt = ROOT_DIR / "results" / "iscx" / "app_detection" / "iscx_app_model.pt"
    else:
        stats_path = ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"
        stats_data = np.load(stats_path, allow_pickle=True)
        mean_vals = stats_data["mean"]
        std_vals = stats_data["std"]
        mean_app = mean_vals
        std_app = std_vals
        app_classes = sorted(list(set(stats_data["y_app"])))
        bin_model_ckpt = ROOT_DIR / "results" / "inceptiontime_binary_vpn_model.pt"
        app_model_ckpt = ROOT_DIR / "results" / "inceptiontime_app_model.pt"

    # Stage 2: Extract Primary Flow via TShark
    flow_tsv = out_path / f"{pcap.stem}_flow.tsv"
    if flow_tsv.exists():
        print(f"[*] Found cached flow TSV: {flow_tsv}")
        df_flow = pd.read_csv(flow_tsv, sep="\t")
    else:
        print("\n[*] Extracting single largest flow with TShark...")
        flow_filter = FlowFilterExtractor()
        df_flow = flow_filter.extract_largest_flow_tshark(str(pcap), output_tsv_path=str(flow_tsv))

    if df_flow.empty:
        print("[!] Error: No valid TCP/UDP packets could be extracted.")
        return

    total_pkts = len(df_flow)
    src_ip = df_flow["src_ip"].iloc[0]
    dst_ip = df_flow["dst_ip"].iloc[0]
    src_port = df_flow["src_port"].iloc[0]
    dst_port = df_flow["dst_port"].iloc[0]
    duration = float(df_flow["timestamp"].iloc[-1]) - float(df_flow["timestamp"].iloc[0])
    
    print(f"[+] Isolated Primary Tunnel Flow: {total_pkts} packets over {duration:.1f}s ({duration/60:.1f} mins)")
    print(f"    Endpoints: {src_ip}:{src_port} <-> {dst_ip}:{dst_port}")

    # Stage 3: Construct Table III Features (m = 60s)
    print("\n[*] Constructing 43 Table III features over sliding windows (m = 60s)...")
    constructor = Table3FeatureConstructor()
    instances = constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=1)

    if len(instances) == 0:
        print("[!] Error: Packet flow duration is insufficient for a 60-second window.")
        return

    print(f"[+] Constructed {len(instances)} time-series instances of shape {instances.shape[1:]}.")
    instances_norm = (instances - mean_vals) / std_vals
    x_tensor = torch.from_numpy(instances_norm).to(device)

    # -------------------------------------------------------------
    # STAGE 4: BINARY VPN DETECTION (VPN vs Non-VPN)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("OBJECTIVE 1: BINARY VPN TRAFFIC DETECTION (VPN vs Non-VPN)")
    print("=" * 80)

    bin_classes = ["Non_VPN", "VPN"]
    bin_model = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
    bin_model.load_state_dict(torch.load(bin_model_ckpt, map_location=device))
    bin_model.to(device)
    bin_model.eval()

    with torch.no_grad():
        logits_bin = bin_model(x_tensor)
        probs_bin = torch.softmax(logits_bin, dim=1).cpu().numpy()
        preds_bin = np.argmax(probs_bin, axis=1)

    vpn_counts = {bin_classes[i]: int(np.sum(preds_bin == i)) for i in range(2)}
    vpn_pct = (vpn_counts["VPN"] / len(preds_bin)) * 100.0
    non_vpn_pct = (vpn_counts["Non_VPN"] / len(preds_bin)) * 100.0
    mean_vpn_conf = float(np.mean(probs_bin[:, 1])) * 100.0

    print(f"BINARY CLASSIFICATION RESULT:")
    print(f"  VPN Tunnel:     {vpn_counts['VPN']:4d} / {len(preds_bin)} windows ({vpn_pct:.2f}%)")
    print(f"  Non-VPN Flow:   {vpn_counts['Non_VPN']:4d} / {len(preds_bin)} windows ({non_vpn_pct:.2f}%)")
    print(f"  Mean VPN Conf:  {mean_vpn_conf:.2f}%")

    # 1D-CAM Explainability on VPN Detection (WHY IS IT VPN?)
    print("\n[*] Generating 1D-CAM Explainability for VPN Detection (WHY IS IT VPN?)...")
    bin_explainer = InceptionTimeExplainer(bin_model, bin_classes, device=device)
    median_idx = len(instances_norm) // 2
    exp_vpn = bin_explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]), target_class=1)

    vpn_cam_file = out_path / f"vpn_explanation_{pcap.stem}.png"
    bin_explainer.plot_explanation(exp_vpn, str(vpn_cam_file))

    print(f"\n[+] VPN Decision Justification (CAM Analysis):")
    print(f"  Target: {exp_vpn['predicted_class']} (Confidence: {exp_vpn['confidence']*100:.1f}%)")
    print(f"  Top 5 Table III Features Proving VPN Tunnel Encapsulation:")
    for i, feat in enumerate(exp_vpn["top_features"][:5], 1):
        print(f"    {i}. {feat['feature']:18s}: {feat['importance_percent']:.1f}% attribution")

    # -------------------------------------------------------------
    # STAGE 5: APPLICATION IDENTIFICATION
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"OBJECTIVE 2: IN-VPN APPLICATION IDENTIFICATION ({len(app_classes)} Classes)")
    print("=" * 80)

    instances_norm_app = (instances - mean_app) / std_app
    x_tensor_app = torch.from_numpy(instances_norm_app).to(device)

    app_model = InceptionTime(in_channels=43, num_classes=len(app_classes), num_blocks=2, depth_per_block=3, nb_filters=32)
    app_model.load_state_dict(torch.load(app_model_ckpt, map_location=device))
    app_model.to(device)
    app_model.eval()

    with torch.no_grad():
        logits_app = app_model(x_tensor_app)
        probs_app = torch.softmax(logits_app, dim=1).cpu().numpy()
        preds_app = np.argmax(probs_app, axis=1)

    app_pred_counts = pd.Series([app_classes[p] for p in preds_app]).value_counts()
    dominant_app = app_pred_counts.index[0]
    dominant_pct = (app_pred_counts.iloc[0] / len(preds_app)) * 100.0

    print(f"APPLICATION IDENTIFICATION RESULT:")
    print(f"  Dominant App:   {dominant_app} ({dominant_pct:.2f}% of windows)")
    print(f"\nWindow Distribution across {len(app_classes)} Classes:")
    for app_name, cnt in app_pred_counts.items():
        print(f"  {app_name:20s}: {cnt:4d} windows ({cnt/len(preds_app)*100:.2f}%)")

    # Metrics vs Ground Truth
    gt_matched = ground_truth_app
    y_true = [1] * len(preds_app)
    y_pred = [1 if app_classes[p].lower() == gt_matched.lower() else 0 for p in preds_app]
    app_acc = accuracy_score(y_true, y_pred) * 100.0
    app_f1 = f1_score(y_true, y_pred, zero_division=0)
    app_prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    app_rec = recall_score(y_true, y_pred, zero_division=0) * 100.0

    print(f"\nPERFORMANCE MATRIX (Ground Truth: {ground_truth_app}):")
    print(f"  Accuracy:  {app_acc:.2f}%")
    print(f"  Precision: {app_prec:.2f}%")
    print(f"  Recall:    {app_rec:.2f}%")
    print(f"  F1-Score:  {app_f1:.4f}")

    # 1D-CAM for Application
    print("\n[*] Generating 1D-CAM Explainability for Application Classification...")
    app_explainer = InceptionTimeExplainer(app_model, app_classes, device=device)
    exp_app = app_explainer.explain_instance(torch.from_numpy(instances_norm_app[median_idx]))
    app_cam_file = out_path / f"app_explanation_{pcap.stem}.png"
    app_explainer.plot_explanation(exp_app, str(app_cam_file))

    print(f"\n[+] Application Decision Justification:")
    print(f"  Top Contributing Features for {exp_app['predicted_class']}:")
    for i, feat in enumerate(exp_app["top_features"][:5], 1):
        print(f"    {i}. {feat['feature']:18s}: {feat['importance_percent']:.1f}% attribution")

    # Save complete JSON report
    report = {
        "pcap": str(pcap),
        "model_suite": model_suite,
        "duration_seconds": duration,
        "total_packets": total_pkts,
        "sliding_windows": len(instances),
        "binary_vpn": {
            "vpn_percent": vpn_pct,
            "non_vpn_percent": non_vpn_pct,
            "mean_vpn_confidence": mean_vpn_conf,
            "top_vpn_features": exp_vpn["top_features"][:5]
        },
        "application": {
            "dominant_app": dominant_app,
            "dominant_percent": dominant_pct,
            "accuracy_percent": app_acc,
            "precision_percent": app_prec,
            "recall_percent": app_rec,
            "f1_score": app_f1,
            "prediction_distribution": app_pred_counts.to_dict(),
            "top_app_features": exp_app["top_features"][:5]
        }
    }
    json_path = out_path / f"evaluation_{pcap.stem}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[+] Full report saved to: {json_path}")
    print(f"[+] VPN CAM Plot:         {vpn_cam_file}")
    print(f"[+] App CAM Plot:         {app_cam_file}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate any PCAP for VPN Tunnel Detection & Application Identification")
    parser.add_argument("--pcap-path", type=str, default=r"C:\Users\anilh\Downloads\vpn_youtube_A.pcap")
    parser.add_argument("--ground-truth", type=str, default="Youtube")
    parser.add_argument("--model-suite", type=str, choices=["zenodo", "iscx"], default="zenodo", help="Choose model suite (zenodo or iscx)")
    args = parser.parse_args()
    evaluate_capture(args.pcap_path, args.ground_truth, model_suite=args.model_suite)
