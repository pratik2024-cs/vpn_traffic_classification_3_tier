"""
Master Execution Pipeline: Kotak et al. (IEEE TNSM 2025)
Location: scripts/run_paper_pipeline.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach

Workflow:
1. Initial Preprocessing: Filter single largest flow per PCAP using TShark -> Raw TSV.
2. Feature Construction: Compute 43 Table III features per second -> Sliding window m=60s.
3. Dataset Standardization: Z-score normalization (mean=0, std=1).
4. Model Training: Train InceptionTime on VPN application, category, and binary detection.
5. Evaluation & Explainability: Compute metrics and generate 1D-CAM temporal explanations.
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.pcap_inspector import scan_dataset
from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer
from src.evaluation.evaluator import ClassificationEvaluator
from src.explainability.cam_explainer import InceptionTimeExplainer


def main():
    parser = argparse.ArgumentParser(description="Reproduction Pipeline for Kotak et al. (2025)")
    parser.add_argument("--data-dir", type=str, default=r"C:\Users\anilh\project\time_series\data\raw\Dataset")
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results"))
    parser.add_argument("--raw-feature-dir", type=str, default=str(ROOT_DIR / "data" / "raw_features"))
    parser.add_argument("--processed-dir", type=str, default=str(ROOT_DIR / "data" / "processed"))
    parser.add_argument("--window-m", type=int, default=60, help="Sliding window length m in seconds")
    parser.add_argument("--slide-step", type=int, default=1, help="Sliding window step in seconds")
    parser.add_argument("--batch-size", type=int, default=64, help="Optimal batch size for RTX 2050")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs with Early Stopping")
    parser.add_argument("--max-instances-per-file", type=int, default=200, help="Instances per capture for balanced training")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_feat_dir = Path(args.raw_feature_dir)
    raw_feat_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(args.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("VPN-ENCRYPTED TRAFFIC CLASSIFICATION USING TIME-SERIES APPROACH")
    print("Methodology: Single Largest Flow Extraction + Table III (43 Features) + InceptionTime")
    print(f"Window Length: m = {args.window_m} seconds | Slide Step: {args.slide_step} second")
    print("=" * 80)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[+] Active Execution Device: {device}")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    Available VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # -----------------------------------------------------------------
    # STAGE 1: SCAN DATASET AND GENERATE MANIFEST
    # -----------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 1: Dataset Scan & Manifest Creation")
    print("-" * 70)
    manifest_df = scan_dataset(args.data_dir)
    print(f"[+] Total PCAP files found: {len(manifest_df)}")
    manifest_df.to_csv(out_dir / "dataset_manifest.csv", index=False)

    # -----------------------------------------------------------------
    # STAGE 2: INITIAL PREPROCESSING (SINGLE LARGEST FLOW EXTRACTION)
    # -----------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 2: Initial Preprocessing (Single Largest Flow Extraction via TShark)")
    print("-" * 70)
    
    flow_filter = FlowFilterExtractor()
    feature_constructor = Table3FeatureConstructor()
    
    cache_npz = proc_dir / f"table3_dataset_m{args.window_m}.npz"

    if cache_npz.exists():
        print(f"[+] Found cached preprocessed instances: {cache_npz}")
        cached_data = np.load(cache_npz, allow_pickle=True)
        all_instances = cached_data["X"]
        all_apps = cached_data["y_app"]
        all_cats = cached_data["y_cat"]
        all_vpns = cached_data["y_vpn"]
        all_countries = cached_data["countries"]
    else:
        instances_list = []
        app_list = []
        cat_list = []
        vpn_list = []
        country_list = []

        total_files = len(manifest_df)
        for idx, row in manifest_df.iterrows():
            pcap_path = row["filepath"]
            app_name = row["application"]
            cat_name = row["category"]
            vpn_status = row["vpn_label"]
            country = row["country"]
            filename = row["filename"]

            # Define intermediate TSV file for the single largest flow
            base_stem = Path(filename).stem
            tsv_path = raw_feat_dir / f"{country}_{vpn_status}_{base_stem}.tsv"

            print(f"[{idx+1:02d}/{total_files:02d}] {country:7s} | {vpn_status:7s} | {app_name:18s} ... ", end="", flush=True)

            if tsv_path.exists():
                df_flow = pd.read_csv(tsv_path, sep="\t")
            else:
                try:
                    df_flow = flow_filter.extract_largest_flow_tshark(pcap_path, output_tsv_path=str(tsv_path))
                except Exception as e:
                    print(f"[Error: {e}]")
                    continue

            if df_flow.empty:
                print("-> 0 packets")
                continue

            # Stage 3: Construct Table III Features (43 features) & Sliding Windows (m=60s)
            inst = feature_constructor.construct_sliding_windows(
                df_flow,
                window_seconds=args.window_m,
                slide_step_seconds=args.slide_step
            )

            if len(inst) > args.max_instances_per_file:
                # Subsample evenly to avoid class volume skew
                indices = np.linspace(0, len(inst) - 1, args.max_instances_per_file, dtype=int)
                inst = inst[indices]

            print(f"-> {len(inst)} instances (shape: {inst.shape[1:] if len(inst)>0 else 'None'})")

            for item in inst:
                instances_list.append(item)
                app_list.append(app_name)
                cat_list.append(cat_name)
                vpn_list.append(vpn_status)
                country_list.append(country)

        all_instances = np.array(instances_list, dtype=np.float32)
        all_apps = np.array(app_list)
        all_cats = np.array(cat_list)
        all_vpns = np.array(vpn_list)
        all_countries = np.array(country_list)

        # Stage 3.2: Standardization (Z-score normalization) across the entire dataset
        # X shape: (N, Channels=43, Time=60)
        print("\n[*] Performing Z-score standardization across all 43 features...")
        mean_vals = np.mean(all_instances, axis=(0, 2), keepdims=True)
        std_vals = np.std(all_instances, axis=(0, 2), keepdims=True)
        std_vals[std_vals == 0.0] = 1.0  # Prevent divide-by-zero on zero-variance bins
        all_instances = (all_instances - mean_vals) / std_vals

        # Save to cache
        np.savez_compressed(
            cache_npz,
            X=all_instances,
            y_app=all_apps,
            y_cat=all_cats,
            y_vpn=all_vpns,
            countries=all_countries,
            mean=mean_vals,
            std=std_vals
        )
        print(f"[+] Cached {len(all_instances)} standardized instances to {cache_npz}")

    print(f"\n[+] Dataset Ready: Shape = {all_instances.shape} (N_instances, Channels=43, Time={args.window_m}s)")

    # -----------------------------------------------------------------
    # STAGE 4: PRIMARY OBJECTIVE 1 - APPLICATION IDENTIFICATION (IN-VPN)
    # -----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 4: PRIMARY OBJECTIVE 1 - APPLICATION IDENTIFICATION INSIDE VPN")
    print("=" * 80)

    # Filter only VPN-encapsulated instances
    vpn_mask = (all_vpns == "VPN")
    X_vpn = all_instances[vpn_mask]
    y_vpn_apps_raw = all_apps[vpn_mask]
    countries_vpn = all_countries[vpn_mask]

    unique_apps = sorted(list(set(y_vpn_apps_raw)))
    app_to_id = {name: i for i, name in enumerate(unique_apps)}
    y_vpn_ids = np.array([app_to_id[name] for name in y_vpn_apps_raw], dtype=np.int64)

    print(f"[+] Total VPN Instances: {len(X_vpn)} across {len(unique_apps)} applications:")
    print(f"    {unique_apps}")

    # Capture-Disjoint Partitioning (Zero-Leakage):
    # Train/Val: Canada + England | Test: Japan (Out-of-Distribution geographic evaluation)
    train_val_idx = (countries_vpn != "Japan")
    test_idx = (countries_vpn == "Japan")

    X_train_val = X_vpn[train_val_idx]
    y_train_val = y_vpn_ids[train_val_idx]
    X_test = X_vpn[test_idx]
    y_test = y_vpn_ids[test_idx]

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20, random_state=42, stratify=y_train_val
    )

    print(f"[+] Capture-Disjoint Split: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=args.batch_size, shuffle=False)

    # InceptionTime Model: in_channels=43, seq_len=60
    model_app = InceptionTime(
        in_channels=43,
        num_classes=len(unique_apps),
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32,
        kernel_sizes=[9, 19, 39]
    )

    trainer_app = Trainer(model_app, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Application Identification...")
    trainer_app.fit(train_loader, val_loader, epochs=args.epochs, patience=7)

    # Evaluate on Test Set
    _, _, _, targets_app, preds_app = trainer_app.evaluate(test_loader)
    evaluator_app = ClassificationEvaluator(unique_apps)
    app_results = evaluator_app.compute_metrics(targets_app, preds_app)
    evaluator_app.print_summary(app_results, task_title="In-VPN Application Identification")

    # Save model checkpoint and metrics
    torch.save(model_app.state_dict(), out_dir / "inceptiontime_app_model.pt")
    with open(out_dir / "app_identification_metrics.json", "w") as f:
        json.dump(app_results, f, indent=2)

    # -----------------------------------------------------------------
    # STAGE 5: EXPLAINABILITY (1D-CAM) FOR TRAINED INCEPTIONTIME
    # -----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 5: EXPLAINABLE AI (XAI) - 1D CLASS ACTIVATION MAPPING")
    print("=" * 80)

    xai_dir = out_dir / "xai"
    xai_dir.mkdir(parents=True, exist_ok=True)
    explainer = InceptionTimeExplainer(model_app, unique_apps, device=device)

    # Pick sample instances for top applications (e.g. Youtube, Netflix, Skype)
    for sample_app in ["Youtube", "Netflix", "GoogleMeets", "Telegram_chat"]:
        if sample_app not in app_to_id:
            continue
        sample_class_id = app_to_id[sample_app]
        indices = np.where(y_test == sample_class_id)[0]
        if len(indices) > 0:
            sample_tensor = torch.from_numpy(X_test[indices[0]])
            exp = explainer.explain_instance(sample_tensor)
            plot_path = xai_dir / f"cam_explanation_{sample_app}.png"
            explainer.plot_explanation(exp, str(plot_path))
            print(f"  [{sample_app}] Predicted: {exp['predicted_class']} ({exp['confidence']*100:.1f}%)")
            print(f"    Top Feature: {exp['top_features'][0]['feature']} ({exp['top_features'][0]['importance_percent']:.1f}%)")

    # -----------------------------------------------------------------
    # STAGE 6: PRIMARY OBJECTIVE 2 - APPLICATION CATEGORY CLASSIFICATION
    # -----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 6: PRIMARY OBJECTIVE 2 - CATEGORY CLASSIFICATION (STREAMING, VOIP, CHAT, FILE)")
    print("=" * 80)

    y_vpn_cats_raw = all_cats[vpn_mask]
    unique_cats = sorted(list(set(y_vpn_cats_raw)))
    cat_to_id = {name: i for i, name in enumerate(unique_cats)}
    y_vpn_cat_ids = np.array([cat_to_id[name] for name in y_vpn_cats_raw], dtype=np.int64)

    y_cat_tr_val = y_vpn_cat_ids[train_val_idx]
    y_cat_test = y_vpn_cat_ids[test_idx]
    _, _, y_cat_tr, y_cat_val = train_test_split(X_train_val, y_cat_tr_val, test_size=0.20, random_state=42, stratify=y_cat_tr_val)

    train_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_cat_tr)), batch_size=args.batch_size, shuffle=True)
    val_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_cat_val)), batch_size=args.batch_size, shuffle=False)
    test_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_cat_test)), batch_size=args.batch_size, shuffle=False)

    model_cat = InceptionTime(in_channels=43, num_classes=len(unique_cats), num_blocks=2, depth_per_block=3, nb_filters=32)
    trainer_cat = Trainer(model_cat, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Category Classification...")
    trainer_cat.fit(train_cat_loader, val_cat_loader, epochs=args.epochs, patience=7)

    _, _, _, targets_cat, preds_cat = trainer_cat.evaluate(test_cat_loader)
    evaluator_cat = ClassificationEvaluator(unique_cats)
    cat_results = evaluator_cat.compute_metrics(targets_cat, preds_cat)
    evaluator_cat.print_summary(cat_results, task_title="In-VPN Application Category Classification")

    torch.save(model_cat.state_dict(), out_dir / "inceptiontime_category_model.pt")
    with open(out_dir / "category_classification_metrics.json", "w") as f:
        json.dump(cat_results, f, indent=2)

    # -----------------------------------------------------------------
    # STAGE 7: PRIMARY OBJECTIVE 3 - VPN DETECTION (VPN VS NON-VPN)
    # -----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 7: PRIMARY OBJECTIVE 3 - BINARY VPN TRAFFIC DETECTION")
    print("=" * 80)

    y_bin_raw = (all_vpns == "VPN").astype(np.int64)
    bin_classes = ["Non_VPN", "VPN"]

    tr_val_bin_idx = (all_countries != "Japan")
    test_bin_idx = (all_countries == "Japan")

    X_bin_tr_val = all_instances[tr_val_bin_idx]
    y_bin_tr_val = y_bin_raw[tr_val_bin_idx]
    X_bin_test = all_instances[test_bin_idx]
    y_bin_test = y_bin_raw[test_bin_idx]

    X_bin_tr, X_bin_val, y_bin_tr, y_bin_val = train_test_split(
        X_bin_tr_val, y_bin_tr_val, test_size=0.20, random_state=42, stratify=y_bin_tr_val
    )

    train_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_tr), torch.from_numpy(y_bin_tr)), batch_size=args.batch_size, shuffle=True)
    val_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_val), torch.from_numpy(y_bin_val)), batch_size=args.batch_size, shuffle=False)
    test_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_test), torch.from_numpy(y_bin_test)), batch_size=args.batch_size, shuffle=False)

    model_bin = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
    trainer_bin = Trainer(model_bin, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Binary VPN Detection...")
    trainer_bin.fit(train_bin_loader, val_bin_loader, epochs=args.epochs, patience=7)

    _, _, _, targets_bin, preds_bin = trainer_bin.evaluate(test_bin_loader)
    evaluator_bin = ClassificationEvaluator(bin_classes)
    bin_results = evaluator_bin.compute_metrics(targets_bin, preds_bin)
    evaluator_bin.print_summary(bin_results, task_title="VPN vs Non-VPN Binary Detection")

    torch.save(model_bin.state_dict(), out_dir / "inceptiontime_binary_vpn_model.pt")
    with open(out_dir / "vpn_binary_metrics.json", "w") as f:
        json.dump(bin_results, f, indent=2)

    print("\n" + "=" * 80)
    print("[+] FULL REPRODUCTION PIPELINE FINISHED SUCCESSFULLY!")
    print(f"[+] All artifacts, models, and metrics saved to: {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
