"""
Master Reproduction Pipeline Driver
Location: scripts/run_reproduction_pipeline.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Description:
Executes the end-to-end reproduction:
1. Scans raw author PCAPs from C:\\Users\\anilh\\project\\time_series\\data\\raw\\Dataset
2. Extracts multivariate time-series sequences (Signed Length, IAT, Cumulative Volume, Direction)
3. Establishes zero-leakage capture-disjoint train/val/test splits
4. Trains and validates InceptionTime on:
   - Primary Objective 1: Fine-Grained Application Identification inside VPN
   - Primary Objective 2: Application Category Classification
   - Primary Objective 3: VPN Traffic Identification (VPN vs Non-VPN)
5. Generates comprehensive evaluation reports & confusion matrices.
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.pcap_inspector import scan_dataset, generate_inventory_report
from src.data.flow_extractor import FlowTimeSeriesExtractor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer
from src.evaluation.evaluator import ClassificationEvaluator


def main():
    parser = argparse.ArgumentParser(description="Master Reproduction Pipeline Driver")
    parser.add_argument("--data-dir", type=str, default=r"C:\Users\anilh\project\time_series\data\raw\Dataset")
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results"))
    parser.add_argument("--processed-dir", type=str, default=str(ROOT_DIR / "data" / "processed"))
    parser.add_argument("--max-flows-per-file", type=int, default=150, help="Max flows per PCAP to balance dataset and ensure fast extraction")
    parser.add_argument("--batch-size", type=int, default=64, help="Optimal batch size for RTX 2050 (4GB VRAM)")
    parser.add_argument("--epochs", type=int, default=25, help="Epochs with Early Stopping")
    parser.add_argument("--seq-len", type=int, default=100, help="Time-series sequence length")
    args = parser.parse_args()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    proc_path = Path(args.processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("REPRODUCTION OF VPN-ENCRYPTED TRAFFIC CLASSIFICATION (TIME-SERIES APPROACH)")
    print("Primary Model: InceptionTime (Kotak et al., IEEE TNSM 2025)")
    print("=" * 80)

    # -------------------------------------------------------------
    # 1. HARDWARE DEVICE VALIDATION
    # -------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n--- 1. Execution Device Validation ---")
    print(f"Active Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        print("[+] Automatic Mixed Precision (AMP) enabled for Ampere Tensor Cores.")
    else:
        print("[*] Running on CPU (12th Gen Intel i5-12450H). Optimized batch size and threading enabled.")

    # -------------------------------------------------------------
    # 2. DATASET INVENTORY SCAN
    # -------------------------------------------------------------
    print("\n--- 2. Dataset Scanning & Manifest Generation ---")
    manifest_df = scan_dataset(args.data_dir)
    print(f"[+] Total PCAP captures indexed: {len(manifest_df)}")
    print(f"[+] Countries: {manifest_df['country'].unique().tolist()}")
    print(f"[+] Encapsulation modes: {manifest_df['vpn_label'].unique().tolist()}")
    print(f"[+] Target Application Classes: {len(manifest_df['application'].unique())} applications")

    # Save manifest
    manifest_df.to_csv(out_path / "dataset_manifest.csv", index=False)

    # -------------------------------------------------------------
    # 3. FEATURE EXTRACTION & TIME-SERIES CACHING
    # -------------------------------------------------------------
    print("\n--- 3. Time-Series Feature Extraction ---")
    extractor = FlowTimeSeriesExtractor(sequence_length=args.seq_len)
    
    cache_file = proc_path / f"extracted_dataset_L{args.seq_len}.npz"
    if cache_file.exists():
        print(f"[+] Found cached preprocessed features: {cache_file}")
        data = np.load(cache_file, allow_pickle=True)
        all_samples = data["X"]
        all_apps = data["y_app"]
        all_cats = data["y_cat"]
        all_vpns = data["y_vpn"]
        all_countries = data["countries"]
        app_list = data["app_names"].tolist()
        cat_list = data["cat_names"].tolist()
    else:
        print(f"[*] Extracting multivariate time-series sequences from raw PCAPs...")
        samples_list = []
        app_labels = []
        cat_labels = []
        vpn_labels = []
        countries = []

        total_files = len(manifest_df)
        for idx, row in manifest_df.iterrows():
            pcap_path = row["filepath"]
            app = row["application"]
            cat = row["category"]
            vpn = row["vpn_label"]
            country = row["country"]

            print(f"[{idx+1:02d}/{total_files:02d}] Processing {row['filename'][:45]:45s} | {vpn} | {app}...", end="", flush=True)
            flows = extractor.extract_from_pcap(pcap_path, max_flows=args.max_flows_per_file)
            print(f" -> {len(flows)} windows")

            for f in flows:
                # Transpose from (Seq_Len, Channels=4) to PyTorch InceptionTime format: (Channels=4, Seq_Len)
                samples_list.append(f.T)
                app_labels.append(app)
                cat_labels.append(cat)
                vpn_labels.append(vpn)
                countries.append(country)

        all_samples = np.array(samples_list, dtype=np.float32)
        all_apps = np.array(app_labels)
        all_cats = np.array(cat_labels)
        all_vpns = np.array(vpn_labels)
        all_countries = np.array(countries)

        app_list = sorted(list(set(all_apps)))
        cat_list = sorted(list(set(all_cats)))

        # Cache extracted tensors
        np.savez_compressed(
            cache_file,
            X=all_samples,
            y_app=all_apps,
            y_cat=all_cats,
            y_vpn=all_vpns,
            countries=all_countries,
            app_names=np.array(app_list),
            cat_names=np.array(cat_list)
        )
        print(f"\n[+] Feature extraction complete! Saved {len(all_samples)} sequences to {cache_file}")

    print(f"[+] Total Extracted Dataset Shape: {all_samples.shape} (Samples, Channels, Sequence_Length)")

    # -------------------------------------------------------------
    # 4. PRIMARY OBJECTIVE 1: APPLICATION IDENTIFICATION INSIDE VPN
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 4: PRIMARY OBJECTIVE 1 - APPLICATION IDENTIFICATION INSIDE VPN")
    print("Goal: Classify encrypted traffic to determine which application generated it inside the VPN tunnel")
    print("=" * 80)

    # Filter only VPN-encapsulated samples for pure inside-the-tunnel identification
    vpn_mask = (all_vpns == "VPN")
    X_vpn = all_samples[vpn_mask]
    y_vpn_apps_raw = all_apps[vpn_mask]
    vpn_countries = all_countries[vpn_mask]

    # Map string labels to integer classes
    vpn_app_classes = sorted(list(set(y_vpn_apps_raw)))
    app_to_idx = {name: i for i, name in enumerate(vpn_app_classes)}
    y_vpn_apps = np.array([app_to_idx[name] for name in y_vpn_apps_raw], dtype=np.int64)

    print(f"[+] Total VPN Samples: {len(X_vpn)} across {len(vpn_app_classes)} applications: {vpn_app_classes}")

    # ZERO-LEAKAGE SPLIT VALIDATION:
    # We partition by Country/Capture session: Canada + England for Train/Val, Japan for Out-Of-Distribution Test.
    # This guarantees the test set contains zero flows or network artifacts from training captures!
    train_val_mask = (vpn_countries != "Japan")
    test_mask = (vpn_countries == "Japan")

    X_train_val = X_vpn[train_val_mask]
    y_train_val = y_vpn_apps[train_val_mask]
    X_test = X_vpn[test_mask]
    y_test = y_vpn_apps[test_mask]

    # 80/20 Train/Val stratified split on Canada + England captures
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20, random_state=42, stratify=y_train_val
    )

    print(f"[+] Capture-Disjoint Partitioning (Zero-Leakage):")
    print(f"    Train Samples: {len(X_train)} (Canada + England)")
    print(f"    Val Samples:   {len(X_val)} (Canada + England)")
    print(f"    Test Samples:  {len(X_test)} (Japan - Out of Distribution)")

    # PyTorch DataLoaders
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Instantiate InceptionTime Model
    model_app = InceptionTime(
        in_channels=4,
        num_classes=len(vpn_app_classes),
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32
    )

    trainer_app = Trainer(model_app, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Application Identification...")
    trainer_app.fit(train_loader, val_loader, epochs=args.epochs, patience=6)

    # Evaluate on Test Set
    test_loss, test_acc, test_f1, targets, preds = trainer_app.evaluate(test_loader)
    evaluator_app = ClassificationEvaluator(vpn_app_classes)
    app_results = evaluator_app.compute_metrics(targets, preds)
    evaluator_app.print_summary(app_results, task_title="In-VPN Application Identification (InceptionTime)")

    # Save Results
    with open(out_path / "app_identification_results.json", "w") as f:
        json.dump(app_results, f, indent=2)

    # -------------------------------------------------------------
    # 5. PRIMARY OBJECTIVE 2: APPLICATION CATEGORY CLASSIFICATION
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 5: PRIMARY OBJECTIVE 2 - APPLICATION CATEGORY CLASSIFICATION")
    print("Goal: Classify VPN traffic into high-level functional categories (Streaming, VoIP, Chat, FileTransfer)")
    print("=" * 80)

    y_vpn_cats_raw = all_cats[vpn_mask]
    vpn_cat_classes = sorted(list(set(y_vpn_cats_raw)))
    cat_to_idx = {name: i for i, name in enumerate(vpn_cat_classes)}
    y_vpn_cats = np.array([cat_to_idx[name] for name in y_vpn_cats_raw], dtype=np.int64)

    y_cat_train = y_vpn_cats[train_val_mask]
    y_cat_test = y_vpn_cats[test_mask]
    _, _, y_cat_train_split, y_cat_val_split = train_test_split(
        X_train_val, y_cat_train, test_size=0.20, random_state=42, stratify=y_cat_train
    )

    train_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_cat_train_split)), batch_size=args.batch_size, shuffle=True)
    val_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_cat_val_split)), batch_size=args.batch_size, shuffle=False)
    test_cat_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_cat_test)), batch_size=args.batch_size, shuffle=False)

    model_cat = InceptionTime(in_channels=4, num_classes=len(vpn_cat_classes), num_blocks=2, depth_per_block=3, nb_filters=32)
    trainer_cat = Trainer(model_cat, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Application Category Classification...")
    trainer_cat.fit(train_cat_loader, val_cat_loader, epochs=args.epochs, patience=6)

    _, _, _, targets_cat, preds_cat = trainer_cat.evaluate(test_cat_loader)
    evaluator_cat = ClassificationEvaluator(vpn_cat_classes)
    cat_results = evaluator_cat.compute_metrics(targets_cat, preds_cat)
    evaluator_cat.print_summary(cat_results, task_title="In-VPN Application Category Classification")

    with open(out_path / "category_classification_results.json", "w") as f:
        json.dump(cat_results, f, indent=2)

    # -------------------------------------------------------------
    # 6. PRIMARY OBJECTIVE 3: VPN TRAFFIC IDENTIFICATION (VPN VS NON-VPN)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 6: PRIMARY OBJECTIVE 3 - VPN DETECTION (BINARY CLASSIFICATION)")
    print("Goal: Discriminate between VPN-tunneled traffic and Non-VPN traffic")
    print("=" * 80)

    y_vpn_binary = (all_vpns == "VPN").astype(np.int64)
    binary_classes = ["Non_VPN", "VPN"]

    train_val_bin_mask = (all_countries != "Japan")
    test_bin_mask = (all_countries == "Japan")

    X_bin_tr_val = all_samples[train_val_bin_mask]
    y_bin_tr_val = y_vpn_binary[train_val_mask]
    X_bin_test = all_samples[test_bin_mask]
    y_bin_test = y_vpn_binary[test_bin_mask]

    X_bin_tr, X_bin_val, y_bin_tr, y_bin_val = train_test_split(
        X_bin_tr_val, y_bin_tr_val, test_size=0.20, random_state=42, stratify=y_bin_tr_val
    )

    train_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_tr), torch.from_numpy(y_bin_tr)), batch_size=args.batch_size, shuffle=True)
    val_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_val), torch.from_numpy(y_bin_val)), batch_size=args.batch_size, shuffle=False)
    test_bin_loader = DataLoader(TensorDataset(torch.from_numpy(X_bin_test), torch.from_numpy(y_bin_test)), batch_size=args.batch_size, shuffle=False)

    model_bin = InceptionTime(in_channels=4, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
    trainer_bin = Trainer(model_bin, device=device, learning_rate=1e-3)
    print("\n[*] Training InceptionTime for Binary VPN Detection...")
    trainer_bin.fit(train_bin_loader, val_bin_loader, epochs=args.epochs, patience=6)

    _, _, _, targets_bin, preds_bin = trainer_bin.evaluate(test_bin_loader)
    evaluator_bin = ClassificationEvaluator(binary_classes)
    bin_results = evaluator_bin.compute_metrics(targets_bin, preds_bin)
    evaluator_bin.print_summary(bin_results, task_title="VPN vs Non-VPN Identification")

    with open(out_path / "vpn_binary_results.json", "w") as f:
        json.dump(bin_results, f, indent=2)

    print("\n" + "=" * 80)
    print("[+] ALL REPRODUCTION OBJECTIVES COMPLETED SUCCESSFULLY!")
    print(f"Results archived in: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
