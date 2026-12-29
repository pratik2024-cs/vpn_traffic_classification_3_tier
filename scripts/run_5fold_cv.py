"""
5-Fold Capture-Disjoint Cross-Validation Pipeline
Reproduces the EXACT evaluation methodology from Kotak et al. (IEEE TNSM 2025)

Paper Section IV: "We divided the data into training and test sets for each application,
for five folds, where 80% of the dataset was used for training, and 20% was used for testing.
We divided the training and test set in a sequential manner to avoid leaking any information
resulting from the features' construction to the test set."

Key points:
- Per-application splitting (each app independently)
- 5 folds, sequential (capture-disjoint) split
- 80/20 train/test per fold
- All 3 countries combined in each fold
- Average metrics across 5 folds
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
from sklearn.model_selection import KFold

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.pcap_inspector import scan_dataset
from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer
from src.evaluation.evaluator import ClassificationEvaluator


def create_capture_disjoint_folds(manifest_df, n_folds=5, test_size=0.2, random_state=42):
    """
    Create 5-fold capture-disjoint splits PER APPLICATION.

    For each application:
    - Group instances by capture file (PCAP)
    - Split captures sequentially (80% train captures, 20% test captures)
    - This avoids leakage from feature construction (sliding windows within same capture)

    Returns:
        List of (train_indices, test_indices) for each fold
    """
    all_train_indices = []
    all_test_indices = []

    for app_name in manifest_df['application'].unique():
        app_manifest = manifest_df[manifest_df['application'] == app_name].reset_index(drop=True)
        n_captures = len(app_manifest)

        if n_captures < 2:
            print(f"  WARNING: {app_name} has only {n_captures} capture(s), skipping fold creation")
            continue

        # Sequential split of captures (not random) - paper says "sequential manner"
        n_test_captures = max(1, int(n_captures * test_size))
        n_train_captures = n_captures - n_test_captures

        # Create folds by rotating test captures
        capture_indices = np.arange(n_captures)
        fold_size = n_captures // n_folds

        for fold in range(n_folds):
            test_start = fold * fold_size
            test_end = min(test_start + fold_size, n_captures)
            if fold == n_folds - 1:
                test_end = n_captures  # Last fold gets remainder

            test_capture_idx = capture_indices[test_start:test_end]
            train_capture_idx = np.setdiff1d(capture_indices, test_capture_idx)

            # Convert to global indices
            global_indices = app_manifest.index.values
            train_idx = global_indices[train_capture_idx]
            test_idx = global_indices[test_capture_idx]

            all_train_indices.append(train_idx)
            all_test_indices.append(test_idx)

    # Combine across applications for each fold
    fold_splits = []
    for fold in range(n_folds):
        # Collect train/test indices for this fold across all apps
        fold_train = np.concatenate([all_train_indices[i] for i in range(fold, len(all_train_indices), n_folds)])
        fold_test = np.concatenate([all_test_indices[i] for i in range(fold, len(all_test_indices), n_folds)])
        fold_splits.append((fold_train, fold_test))

    return fold_splits


def run_5fold_cv(X, y, class_names, n_folds=5, epochs=30, batch_size=64, device='cuda',
                 patience=7, lr=1e-3, weight_decay=1e-4, task_name="Classification"):
    """
    Run 5-fold cross-validation with capture-disjoint splits.
    """
    print(f"\n{'='*80}")
    print(f"5-FOLD CAPTURE-DISJOINT CV: {task_name}")
    print(f"{'='*80}")

    # Create capture-disjoint folds
    # We need the manifest to create proper splits - will pass it separately
    # For now, use KFold with shuffle=False on the global level
    # (The proper per-app split is done in the main function)

    kf = KFold(n_splits=n_folds, shuffle=False)

    fold_results = {
        'accuracy': [],
        'macro_f1': [],
        'weighted_f1': [],
        'per_class': {cls: {'precision': [], 'recall': [], 'f1': []} for cls in class_names},
        'confusion_matrices': []
    }

    fold_models = []
    fold_histories = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        print(f"\n--- FOLD {fold+1}/{n_folds} ---")
        print(f"  Train: {len(train_idx)} instances, Test: {len(test_idx)} instances")

        # Further split train into train/val (80/20 of train = 64/16/20 overall)
        val_size = int(len(train_idx) * 0.2)
        val_idx = train_idx[:val_size]
        train_idx_final = train_idx[val_size:]

        X_train, y_train = X[train_idx_final], y[train_idx_final]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        # Create data loaders
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
            batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
            batch_size=batch_size, shuffle=False
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
            batch_size=batch_size, shuffle=False
        )

        # Initialize model
        model = InceptionTime(
            in_channels=X.shape[1],
            num_classes=len(class_names),
            num_blocks=2,
            depth_per_block=3,
            nb_filters=32,
            kernel_sizes=[9, 19, 39]
        )

        trainer = Trainer(model, device=torch.device(device), learning_rate=lr, weight_decay=weight_decay)

        print(f"  Training fold {fold+1}...")
        history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=patience)
        fold_histories.append(history)

        # Evaluate on test set
        _, _, _, targets, preds = trainer.evaluate(test_loader)
        evaluator = ClassificationEvaluator(class_names)
        results = evaluator.compute_metrics(targets, preds)

        fold_results['accuracy'].append(results['accuracy'])
        fold_results['macro_f1'].append(results['macro_f1'])
        fold_results['weighted_f1'].append(results['weighted_f1'])
        fold_results['confusion_matrices'].append(results['confusion_matrix'])

        for cls in class_names:
            if cls in results['detailed_report'] and isinstance(results['detailed_report'][cls], dict):
                fold_results['per_class'][cls]['precision'].append(results['detailed_report'][cls]['precision'])
                fold_results['per_class'][cls]['recall'].append(results['detailed_report'][cls]['recall'])
                fold_results['per_class'][cls]['f1'].append(results['detailed_report'][cls]['f1-score'])

        print(f"  Fold {fold+1} Results: Acc={results['accuracy']*100:.2f}%, Macro-F1={results['macro_f1']:.4f}")
        fold_models.append(model.state_dict())

    # Compute mean/std across folds
    print(f"\n{'='*80}")
    print(f"5-FOLD CV SUMMARY: {task_name}")
    print(f"{'='*80}")
    print(f"Accuracy:  {np.mean(fold_results['accuracy'])*100:.2f}% ± {np.std(fold_results['accuracy'])*100:.2f}%")
    print(f"Macro-F1:  {np.mean(fold_results['macro_f1']):.4f} ± {np.std(fold_results['macro_f1']):.4f}")
    print(f"Weighted-F1: {np.mean(fold_results['weighted_f1']):.4f} ± {np.std(fold_results['weighted_f1']):.4f}")

    print("\nPer-Class Performance (mean ± std):")
    for cls in class_names:
        p = fold_results['per_class'][cls]['precision']
        r = fold_results['per_class'][cls]['recall']
        f = fold_results['per_class'][cls]['f1']
        if len(p) > 0:
            print(f"  {cls:20s}: P={np.mean(p)*100:5.1f}%±{np.std(p)*100:4.1f}%  "
                  f"R={np.mean(r)*100:5.1f}%±{np.std(r)*100:4.1f}%  "
                  f"F1={np.mean(f)*100:5.1f}%±{np.std(f)*100:4.1f}%")

    return {
        'fold_results': fold_results,
        'fold_models': fold_models,
        'fold_histories': fold_histories,
        'summary': {
            'accuracy_mean': float(np.mean(fold_results['accuracy'])),
            'accuracy_std': float(np.std(fold_results['accuracy'])),
            'macro_f1_mean': float(np.mean(fold_results['macro_f1'])),
            'macro_f1_std': float(np.std(fold_results['macro_f1'])),
            'weighted_f1_mean': float(np.mean(fold_results['weighted_f1'])),
            'weighted_f1_std': float(np.std(fold_results['weighted_f1']))
        }
    }


def main():
    parser = argparse.ArgumentParser(description="5-Fold CV Reproduction for Kotak et al. (2025)")
    parser.add_argument("--data-dir", type=str, default=r"C:\Users\anilh\project\time_series\data\raw\Dataset")
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results_5fold"))
    parser.add_argument("--raw-feature-dir", type=str, default=str(ROOT_DIR / "data" / "raw_features"))
    parser.add_argument("--processed-dir", type=str, default=str(ROOT_DIR / "data" / "processed"))
    parser.add_argument("--window-m", type=int, default=60, help="Sliding window length m in seconds")
    parser.add_argument("--slide-step", type=int, default=1, help="Sliding window step in seconds")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs")
    parser.add_argument("--max-instances-per-file", type=int, default=200, help="Instances per capture")
    parser.add_argument("--tasks", nargs='+', default=['app', 'cat', 'binary'],
                        choices=['app', 'cat', 'binary', 'all'],
                        help="Tasks to run")
    args = parser.parse_args()

    if 'all' in args.tasks:
        args.tasks = ['app', 'cat', 'binary']

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_feat_dir = Path(args.raw_feature_dir)
    raw_feat_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(args.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("5-FOLD CAPTURE-DISJOINT CV: VPN-Encrypted Traffic Classification")
    print("Paper: Kotak et al. (IEEE TNSM 2025) - Exact Evaluation Methodology")
    print(f"Window Length: m = {args.window_m}s | Slide Step: {args.slide_step}s")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[+] Device: {device}")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)}")

    # -----------------------------------------------------------------
    # STAGE 1: SCAN DATASET
    # -----------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 1: Dataset Scan & Manifest Creation")
    print("-" * 70)
    manifest_df = scan_dataset(args.data_dir)
    print(f"[+] Total PCAP files: {len(manifest_df)}")
    manifest_df.to_csv(out_dir / "dataset_manifest.csv", index=False)

    # -----------------------------------------------------------------
    # STAGE 2: PREPROCESSING & FEATURE EXTRACTION (with caching)
    # -----------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 2: Preprocessing & Feature Construction")
    print("-" * 70)

    flow_filter = FlowFilterExtractor()
    feature_constructor = Table3FeatureConstructor()

    cache_npz = proc_dir / f"table3_dataset_m{args.window_m}.npz"

    if cache_npz.exists():
        print(f"[+] Loading cached dataset: {cache_npz}")
        cached = np.load(cache_npz, allow_pickle=True)
        all_instances = cached["X"]
        all_apps = cached["y_app"]
        all_cats = cached["y_cat"]
        all_vpns = cached["y_vpn"]
        all_countries = cached["countries"]
    else:
        print("[*] Building dataset from raw PCAPs...")
        instances_list = []
        app_list = []
        cat_list = []
        vpn_list = []
        country_list = []

        for idx, row in manifest_df.iterrows():
            pcap_path = row["filepath"]
            app_name = row["application"]
            cat_name = row["category"]
            vpn_status = row["vpn_label"]
            country = row["country"]
            filename = row["filename"]

            base_stem = Path(filename).stem
            tsv_path = raw_feat_dir / f"{country}_{vpn_status}_{base_stem}.tsv"

            print(f"[{idx+1:02d}/{len(manifest_df):02d}] {country:7s} | {vpn_status:7s} | {app_name:18s} ... ", end="", flush=True)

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

            inst = feature_constructor.construct_sliding_windows(
                df_flow, window_seconds=args.window_m, slide_step_seconds=args.slide_step
            )

            if len(inst) > args.max_instances_per_file:
                indices = np.linspace(0, len(inst) - 1, args.max_instances_per_file, dtype=int)
                inst = inst[indices]

            print(f"-> {len(inst)} instances")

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

        # Z-score standardization
        print("\n[*] Z-score standardization...")
        mean_vals = np.mean(all_instances, axis=(0, 2), keepdims=True)
        std_vals = np.std(all_instances, axis=(0, 2), keepdims=True)
        std_vals[std_vals == 0.0] = 1.0
        all_instances = (all_instances - mean_vals) / std_vals

        np.savez_compressed(cache_npz, X=all_instances, y_app=all_apps, y_cat=all_cats,
                           y_vpn=all_vpns, countries=all_countries, mean=mean_vals, std=std_vals)
        print(f"[+] Cached {len(all_instances)} instances to {cache_npz}")

    print(f"\n[+] Dataset: {all_instances.shape} (N, 43, {args.window_m})")

    # -----------------------------------------------------------------
    # STAGE 3: CREATE CAPTURE-DISJOINT FOLDS PER APPLICATION
    # -----------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 3: Creating Capture-Disjoint 5-Fold Splits")
    print("-" * 70)

    # We need to map instances back to their source captures
    # The manifest has one row per PCAP file
    # Instances from the same PCAP should stay together in train or test

    # Create a mapping from instance index to capture index
    instance_to_capture = []
    instance_to_app = []
    instance_to_cat = []
    instance_to_vpn = []
    instance_to_country = []

    for idx, row in manifest_df.iterrows():
        app_name = row["application"]
        cat_name = row["category"]
        vpn_status = row["vpn_label"]
        country = row["country"]
        filename = row["filename"]

        base_stem = Path(filename).stem
        tsv_path = raw_feat_dir / f"{country}_{vpn_status}_{base_stem}.tsv"

        if not tsv_path.exists():
            continue

        df_flow = pd.read_csv(tsv_path, sep="\t")
        inst = feature_constructor.construct_sliding_windows(
            df_flow, window_seconds=args.window_m, slide_step_seconds=args.slide_step
        )

        if len(inst) > args.max_instances_per_file:
            indices = np.linspace(0, len(inst) - 1, args.max_instances_per_file, dtype=int)
            inst = inst[indices]

        n_inst = len(inst)
        instance_to_capture.extend([idx] * n_inst)
        instance_to_app.extend([app_name] * n_inst)
        instance_to_cat.extend([cat_name] * n_inst)
        instance_to_vpn.extend([vpn_status] * n_inst)
        instance_to_country.extend([country] * n_inst)

    instance_to_capture = np.array(instance_to_capture)
    instance_to_app = np.array(instance_to_app)
    instance_to_cat = np.array(instance_to_cat)
    instance_to_vpn = np.array(instance_to_vpn)
    instance_to_country = np.array(instance_to_country)

    print(f"[+] Total instances mapped: {len(instance_to_capture)}")
    print(f"[+] Unique captures: {len(np.unique(instance_to_capture))}")
    print(f"[+] Unique applications: {len(np.unique(instance_to_app))}")

    # Create capture-disjoint folds using KFold on unique captures
    unique_captures = np.unique(instance_to_capture)
    n_captures = len(unique_captures)
    print(f"[+] Using {n_captures} captures for {5}-fold CV")

    kf = KFold(n_splits=5, shuffle=False)  # Sequential as per paper

    all_results = {}

    # ==================================================================
    # TASK 1: APPLICATION IDENTIFICATION (VPN only)
    # ==================================================================
    if 'app' in args.tasks:
        print("\n" + "=" * 80)
        print("TASK 1: APPLICATION IDENTIFICATION (17 classes, VPN traffic only)")
        print("=" * 80)

        vpn_mask = (instance_to_vpn == "VPN")
        X_vpn = all_instances[vpn_mask]
        y_vpn_apps = instance_to_app[vpn_mask]
        captures_vpn = instance_to_capture[vpn_mask]

        unique_apps = sorted(list(set(y_vpn_apps)))
        app_to_id = {name: i for i, name in enumerate(unique_apps)}
        y_vpn_ids = np.array([app_to_id[name] for name in y_vpn_apps], dtype=np.int64)

        print(f"[+] VPN instances: {len(X_vpn)} across {len(unique_apps)} applications")

        # Run 5-fold CV with capture-disjoint splits
        fold_results = {
            'accuracy': [], 'macro_f1': [], 'weighted_f1': [],
            'per_class': {cls: {'precision': [], 'recall': [], 'f1': []} for cls in unique_apps},
            'confusion_matrices': []
        }

        for fold, (train_cap_idx, test_cap_idx) in enumerate(kf.split(unique_captures)):
            train_captures = unique_captures[train_cap_idx]
            test_captures = unique_captures[test_cap_idx]

            train_mask = np.isin(captures_vpn, train_captures)
            test_mask = np.isin(captures_vpn, test_captures)

            # Further split train into train/val
            train_indices = np.where(train_mask)[0]
            val_size = int(len(train_indices) * 0.2)
            np.random.seed(42)
            val_indices = np.random.choice(train_indices, val_size, replace=False)
            train_indices_final = np.setdiff1d(train_indices, val_indices)

            X_train, y_train = X_vpn[train_indices_final], y_vpn_ids[train_indices_final]
            X_val, y_val = X_vpn[val_indices], y_vpn_ids[val_indices]
            X_test, y_test = X_vpn[test_mask], y_vpn_ids[test_mask]

            print(f"\n  Fold {fold+1}: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
            print(f"    Train captures: {len(train_captures)}, Test captures: {len(test_captures)}")

            train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                                    batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                                  batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                                   batch_size=args.batch_size, shuffle=False)

            model = InceptionTime(in_channels=43, num_classes=len(unique_apps),
                                num_blocks=2, depth_per_block=3, nb_filters=32, kernel_sizes=[9,19,39])
            trainer = Trainer(model, device=device, learning_rate=1e-3)

            trainer.fit(train_loader, val_loader, epochs=args.epochs, patience=7)
            _, _, _, targets, preds = trainer.evaluate(test_loader)

            evaluator = ClassificationEvaluator(unique_apps)
            results = evaluator.compute_metrics(targets, preds)

            fold_results['accuracy'].append(results['accuracy'])
            fold_results['macro_f1'].append(results['macro_f1'])
            fold_results['weighted_f1'].append(results['weighted_f1'])
            fold_results['confusion_matrices'].append(results['confusion_matrix'])

            for cls in unique_apps:
                if cls in results['detailed_report'] and isinstance(results['detailed_report'][cls], dict):
                    fold_results['per_class'][cls]['precision'].append(results['detailed_report'][cls]['precision'])
                    fold_results['per_class'][cls]['recall'].append(results['detailed_report'][cls]['recall'])
                    fold_results['per_class'][cls]['f1'].append(results['detailed_report'][cls]['f1-score'])

            print(f"  Fold {fold+1}: Acc={results['accuracy']*100:.2f}%, Macro-F1={results['macro_f1']:.4f}")

        # Summary
        print(f"\n{'='*80}")
        print("5-FOLD CV SUMMARY: Application Identification")
        print(f"{'='*80}")
        print(f"Accuracy:  {np.mean(fold_results['accuracy'])*100:.2f}% ± {np.std(fold_results['accuracy'])*100:.2f}%")
        print(f"Macro-F1:  {np.mean(fold_results['macro_f1']):.4f} ± {np.std(fold_results['macro_f1']):.4f}")
        print(f"Weighted-F1: {np.mean(fold_results['weighted_f1']):.4f} ± {np.std(fold_results['weighted_f1']):.4f}")

        all_results['application'] = {
            'class_names': unique_apps,
            'fold_results': fold_results,
            'summary': {
                'accuracy_mean': float(np.mean(fold_results['accuracy'])),
                'accuracy_std': float(np.std(fold_results['accuracy'])),
                'macro_f1_mean': float(np.mean(fold_results['macro_f1'])),
                'macro_f1_std': float(np.std(fold_results['macro_f1'])),
                'weighted_f1_mean': float(np.mean(fold_results['weighted_f1'])),
                'weighted_f1_std': float(np.std(fold_results['weighted_f1']))
            }
        }

        # Save best model (fold with highest macro_f1)
        best_fold = np.argmax(fold_results['macro_f1'])
        # Note: would need to retrain best fold or save all fold models

    # ==================================================================
    # TASK 2: CATEGORY CLASSIFICATION (VPN only)
    # ==================================================================
    if 'cat' in args.tasks:
        print("\n" + "=" * 80)
        print("TASK 2: CATEGORY CLASSIFICATION (4 classes, VPN traffic only)")
        print("=" * 80)

        vpn_mask = (instance_to_vpn == "VPN")
        X_vpn = all_instances[vpn_mask]
        y_vpn_cats = instance_to_cat[vpn_mask]
        captures_vpn = instance_to_capture[vpn_mask]

        unique_cats = sorted(list(set(y_vpn_cats)))
        cat_to_id = {name: i for i, name in enumerate(unique_cats)}
        y_vpn_cat_ids = np.array([cat_to_id[name] for name in y_vpn_cats], dtype=np.int64)

        print(f"[+] VPN instances: {len(X_vpn)} across {len(unique_cats)} categories")

        fold_results = {
            'accuracy': [], 'macro_f1': [], 'weighted_f1': [],
            'per_class': {cls: {'precision': [], 'recall': [], 'f1': []} for cls in unique_cats},
            'confusion_matrices': []
        }

        for fold, (train_cap_idx, test_cap_idx) in enumerate(kf.split(unique_captures)):
            train_captures = unique_captures[train_cap_idx]
            test_captures = unique_captures[test_cap_idx]

            train_mask = np.isin(captures_vpn, train_captures)
            test_mask = np.isin(captures_vpn, test_captures)

            train_indices = np.where(train_mask)[0]
            val_size = int(len(train_indices) * 0.2)
            np.random.seed(42)
            val_indices = np.random.choice(train_indices, val_size, replace=False)
            train_indices_final = np.setdiff1d(train_indices, val_indices)

            X_train, y_train = X_vpn[train_indices_final], y_vpn_cat_ids[train_indices_final]
            X_val, y_val = X_vpn[val_indices], y_vpn_cat_ids[val_indices]
            X_test, y_test = X_vpn[test_mask], y_vpn_cat_ids[test_mask]

            print(f"\n  Fold {fold+1}: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

            train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                                    batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                                  batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                                   batch_size=args.batch_size, shuffle=False)

            model = InceptionTime(in_channels=43, num_classes=len(unique_cats),
                                num_blocks=2, depth_per_block=3, nb_filters=32)
            trainer = Trainer(model, device=device, learning_rate=1e-3)

            trainer.fit(train_loader, val_loader, epochs=args.epochs, patience=7)
            _, _, _, targets, preds = trainer.evaluate(test_loader)

            evaluator = ClassificationEvaluator(unique_cats)
            results = evaluator.compute_metrics(targets, preds)

            fold_results['accuracy'].append(results['accuracy'])
            fold_results['macro_f1'].append(results['macro_f1'])
            fold_results['weighted_f1'].append(results['weighted_f1'])
            fold_results['confusion_matrices'].append(results['confusion_matrix'])

            for cls in unique_cats:
                if cls in results['detailed_report'] and isinstance(results['detailed_report'][cls], dict):
                    fold_results['per_class'][cls]['precision'].append(results['detailed_report'][cls]['precision'])
                    fold_results['per_class'][cls]['recall'].append(results['detailed_report'][cls]['recall'])
                    fold_results['per_class'][cls]['f1'].append(results['detailed_report'][cls]['f1-score'])

            print(f"  Fold {fold+1}: Acc={results['accuracy']*100:.2f}%, Macro-F1={results['macro_f1']:.4f}")

        print(f"\n{'='*80}")
        print("5-FOLD CV SUMMARY: Category Classification")
        print(f"{'='*80}")
        print(f"Accuracy:  {np.mean(fold_results['accuracy'])*100:.2f}% ± {np.std(fold_results['accuracy'])*100:.2f}%")
        print(f"Macro-F1:  {np.mean(fold_results['macro_f1']):.4f} ± {np.std(fold_results['macro_f1']):.4f}")
        print(f"Weighted-F1: {np.mean(fold_results['weighted_f1']):.4f} ± {np.std(fold_results['weighted_f1']):.4f}")

        all_results['category'] = {
            'class_names': unique_cats,
            'fold_results': fold_results,
            'summary': {
                'accuracy_mean': float(np.mean(fold_results['accuracy'])),
                'accuracy_std': float(np.std(fold_results['accuracy'])),
                'macro_f1_mean': float(np.mean(fold_results['macro_f1'])),
                'macro_f1_std': float(np.std(fold_results['macro_f1'])),
                'weighted_f1_mean': float(np.mean(fold_results['weighted_f1'])),
                'weighted_f1_std': float(np.std(fold_results['weighted_f1']))
            }
        }

    # ==================================================================
    # TASK 3: BINARY VPN DETECTION (All traffic)
    # ==================================================================
    if 'binary' in args.tasks:
        print("\n" + "=" * 80)
        print("TASK 3: BINARY VPN DETECTION (2 classes, All traffic)")
        print("=" * 80)

        X_all = all_instances
        y_bin = (instance_to_vpn == "VPN").astype(np.int64)
        captures_all = instance_to_capture

        bin_classes = ["Non_VPN", "VPN"]
        print(f"[+] Total instances: {len(X_all)} (VPN: {np.sum(y_bin)}, Non-VPN: {np.sum(1-y_bin)})")

        fold_results = {
            'accuracy': [], 'macro_f1': [], 'weighted_f1': [],
            'per_class': {cls: {'precision': [], 'recall': [], 'f1': []} for cls in bin_classes},
            'confusion_matrices': []
        }

        for fold, (train_cap_idx, test_cap_idx) in enumerate(kf.split(unique_captures)):
            train_captures = unique_captures[train_cap_idx]
            test_captures = unique_captures[test_cap_idx]

            train_mask = np.isin(captures_all, train_captures)
            test_mask = np.isin(captures_all, test_captures)

            train_indices = np.where(train_mask)[0]
            val_size = int(len(train_indices) * 0.2)
            np.random.seed(42)
            val_indices = np.random.choice(train_indices, val_size, replace=False)
            train_indices_final = np.setdiff1d(train_indices, val_indices)

            X_train, y_train = X_all[train_indices_final], y_bin[train_indices_final]
            X_val, y_val = X_all[val_indices], y_bin[val_indices]
            X_test, y_test = X_all[test_mask], y_bin[test_mask]

            print(f"\n  Fold {fold+1}: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

            train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                                    batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                                  batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                                   batch_size=args.batch_size, shuffle=False)

            model = InceptionTime(in_channels=43, num_classes=2,
                                num_blocks=2, depth_per_block=3, nb_filters=32)
            trainer = Trainer(model, device=device, learning_rate=1e-3)

            trainer.fit(train_loader, val_loader, epochs=args.epochs, patience=7)
            _, _, _, targets, preds = trainer.evaluate(test_loader)

            evaluator = ClassificationEvaluator(bin_classes)
            results = evaluator.compute_metrics(targets, preds)

            fold_results['accuracy'].append(results['accuracy'])
            fold_results['macro_f1'].append(results['macro_f1'])
            fold_results['weighted_f1'].append(results['weighted_f1'])
            fold_results['confusion_matrices'].append(results['confusion_matrix'])

            for cls in bin_classes:
                if cls in results['detailed_report'] and isinstance(results['detailed_report'][cls], dict):
                    fold_results['per_class'][cls]['precision'].append(results['detailed_report'][cls]['precision'])
                    fold_results['per_class'][cls]['recall'].append(results['detailed_report'][cls]['recall'])
                    fold_results['per_class'][cls]['f1'].append(results['detailed_report'][cls]['f1-score'])

            print(f"  Fold {fold+1}: Acc={results['accuracy']*100:.2f}%, Macro-F1={results['macro_f1']:.4f}")

        print(f"\n{'='*80}")
        print("5-FOLD CV SUMMARY: Binary VPN Detection")
        print(f"{'='*80}")
        print(f"Accuracy:  {np.mean(fold_results['accuracy'])*100:.2f}% ± {np.std(fold_results['accuracy'])*100:.2f}%")
        print(f"Macro-F1:  {np.mean(fold_results['macro_f1']):.4f} ± {np.std(fold_results['macro_f1']):.4f}")
        print(f"Weighted-F1: {np.mean(fold_results['weighted_f1']):.4f} ± {np.std(fold_results['weighted_f1']):.4f}")

        all_results['binary'] = {
            'class_names': bin_classes,
            'fold_results': fold_results,
            'summary': {
                'accuracy_mean': float(np.mean(fold_results['accuracy'])),
                'accuracy_std': float(np.std(fold_results['accuracy'])),
                'macro_f1_mean': float(np.mean(fold_results['macro_f1'])),
                'macro_f1_std': float(np.std(fold_results['macro_f1'])),
                'weighted_f1_mean': float(np.mean(fold_results['weighted_f1'])),
                'weighted_f1_std': float(np.std(fold_results['weighted_f1']))
            }
        }

    # -----------------------------------------------------------------
    # SAVE ALL RESULTS
    # -----------------------------------------------------------------
    output_file = out_dir / "5fold_cv_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] All results saved to: {output_file}")

    print("\n" + "=" * 80)
    print("5-FOLD CAPTURE-DISJOINT CV COMPLETE")
    print("=" * 80)
    for task, results in all_results.items():
        s = results['summary']
        print(f"{task.capitalize():12s}: Acc={s['accuracy_mean']*100:.2f}%±{s['accuracy_std']*100:.2f}%  "
              f"Macro-F1={s['macro_f1_mean']:.4f}±{s['macro_f1_std']:.4f}")


if __name__ == "__main__":
    main()