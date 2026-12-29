"""
Outside / External Dataset Evaluator & Explainability Runner
Location: scripts/evaluate_outside_pcap.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Methodological Purpose:
Enables researchers to validate the trained InceptionTime model on ANY new, external,
unseen PCAP file (not in the training or testing dataset).
Outputs:
1. Classification predictions and confidence scores across the capture.
2. 1D Class Activation Mapping (CAM) explaining WHY the decision was made.
3. Top contributing Table III features (Time Delta, Packet Size, Accumulated Volume).
"""

import sys
import os
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.explainability.cam_explainer import InceptionTimeExplainer


def evaluate_external_pcap(
    pcap_path: str,
    model_checkpoint: str,
    stats_npz_path: str,
    output_dir: str,
    ground_truth_label: str = None
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("EXTERNAL DATASET EVALUATION & EXPLAINABILITY PIPELINE")
    print(f"Target PCAP: {pcap_path}")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Execution Device: {device}")

    # Stage 1: Load Normalization Statistics
    print("\n[*] Loading dataset normalization parameters...")
    stats_data = np.load(stats_npz_path, allow_pickle=True)
    mean_vals = stats_data["mean"]  # Shape: (1, 43, 1)
    std_vals = stats_data["std"]    # Shape: (1, 43, 1)
    class_names = sorted(list(set(stats_data["y_app"])))
    print(f"[+] Target Application Classes ({len(class_names)}): {class_names}")

    # Stage 2: Initial Preprocessing (Single Largest Flow Extraction)
    print("\n[*] Extracting single largest flow from external capture...")
    flow_filter = FlowFilterExtractor()
    tsv_cached = out_path / f"{Path(pcap_path).stem}_flow.tsv"
    if tsv_cached.exists():
        print(f"[*] Found cached extracted flow: {tsv_cached}")
        df_flow = pd.read_csv(tsv_cached, sep="\t")
    else:
        df_flow = flow_filter.extract_largest_flow_tshark(pcap_path, output_tsv_path=str(tsv_cached))
    
    if df_flow.empty:
        print("[!] Error: No valid TCP/UDP packets could be extracted from the target PCAP.")
        return

    print(f"[+] Successfully isolated primary flow: {len(df_flow)} packets.")

    # Stage 3: Feature Construction (Table III: 43 features, m=60s)
    print("\n[*] Constructing 43 Table III features over sliding windows (m = 60s)...")
    feature_constructor = Table3FeatureConstructor()
    instances = feature_constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=1)

    if len(instances) == 0:
        print("[!] Error: Packet flow duration is insufficient for a 60-second window.")
        return

    print(f"[+] Constructed {len(instances)} time-series instances of shape {instances.shape[1:]}.")

    # Stage 4: Apply Training Dataset Z-score Standardization
    instances_norm = (instances - mean_vals) / std_vals

    # Stage 5: Load Trained InceptionTime Model
    print("\n[*] Loading InceptionTime model weights...")
    model = InceptionTime(
        in_channels=43,
        num_classes=len(class_names),
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32
    )
    model.load_state_dict(torch.load(model_checkpoint, map_location=device))
    model.to(device)
    model.eval()

    # Stage 6: Inference
    print("\n[*] Running inference across all windows...")
    x_tensor = torch.from_numpy(instances_norm).to(device)
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    # Aggregate predictions across the capture
    window_preds = [class_names[p] for p in preds]
    pred_counts = pd.Series(window_preds).value_counts()
    dominant_app = pred_counts.index[0]
    dominant_pct = (pred_counts.iloc[0] / len(preds)) * 100.0

    print("\n" + "=" * 50)
    print(f"IDENTIFIED APPLICATION: {dominant_app.upper()}")
    print(f"Dominant Application: {dominant_app} ({dominant_pct:.1f}% of windows)")
    print("=" * 50)
    print("\nWindow-by-Window Prediction Distribution:")
    for app, count in pred_counts.items():
        print(f"  {app:20s}: {count:4d} windows ({count/len(preds)*100:.1f}%)")

    # Evaluation against ground truth if provided
    performance_metrics = {}
    if ground_truth_label:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        gt_norm = ground_truth_label.lower().replace("_", "").replace("-", "")
        # Find matching class name
        matched_gt = None
        for c in class_names:
            if c.lower().replace("_", "").replace("-", "") == gt_norm:
                matched_gt = c
                break
        if matched_gt is None:
            matched_gt = ground_truth_label

        y_true_binary = [1 if p.lower() == matched_gt.lower() else 0 for p in [matched_gt] * len(preds)]
        y_pred_binary = [1 if p.lower() == matched_gt.lower() else 0 for p in window_preds]

        acc = accuracy_score(y_true_binary, y_pred_binary) * 100.0
        prec = precision_score(y_true_binary, y_pred_binary, zero_division=0) * 100.0
        rec = recall_score(y_true_binary, y_pred_binary, zero_division=0) * 100.0
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)

        performance_metrics = {
            "ground_truth": matched_gt,
            "accuracy_percent": acc,
            "precision_percent": prec,
            "recall_percent": rec,
            "f1_score": f1
        }

        print("\n" + "=" * 50)
        print(f"PERFORMANCE METRICS (Ground Truth: {matched_gt})")
        print("=" * 50)
        print(f"  Accuracy:  {acc:.2f}%")
        print(f"  Precision: {prec:.2f}%")
        print(f"  Recall:    {rec:.2f}%")
        print(f"  F1-Score:  {f1:.4f}")
        print("=" * 50)

    # Stage 7: Generate 1D-CAM Explainability Visualization
    print("\n[*] Generating 1D Class Activation Mapping (CAM) explanation...")
    explainer = InceptionTimeExplainer(model, class_names, device=device)
    median_idx = len(instances_norm) // 2
    exp = explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]))

    plot_file = out_path / f"external_explanation_{Path(pcap_path).stem}.png"
    explainer.plot_explanation(exp, str(plot_file))

    print(f"\n[+] Decision Explanation:")
    print(f"  Predicted Label: {exp['predicted_class']} (Confidence: {exp['confidence']*100:.1f}%)")
    print(f"  Top Contributing Features from Table III:")
    for i, feat in enumerate(exp["top_features"], 1):
        print(f"    {i}. {feat['feature']:18s}: {feat['importance_percent']:.1f}% contribution")

    # Save summary report
    report = {
        "source_pcap": pcap_path,
        "dominant_application": dominant_app,
        "dominant_percentage": dominant_pct,
        "window_count": len(instances),
        "prediction_distribution": pred_counts.to_dict(),
        "performance_metrics": performance_metrics,
        "explanation": exp
    }
    with open(out_path / f"external_eval_{Path(pcap_path).stem}.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[+] Detailed evaluation report saved to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Outside PCAP on Trained Model")
    parser.add_argument("--pcap-path", type=str, required=True, help="Path to external PCAP file")
    parser.add_argument("--model-path", type=str, default=str(ROOT_DIR / "results" / "inceptiontime_app_model.pt"))
    parser.add_argument("--stats-path", type=str, default=str(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results" / "external_eval"))
    parser.add_argument("--ground-truth", type=str, default=None, help="Optional true application name")
    args = parser.parse_args()

    evaluate_external_pcap(
        args.pcap_path,
        args.model_path,
        args.stats_path,
        args.output_dir,
        args.ground_truth
    )
