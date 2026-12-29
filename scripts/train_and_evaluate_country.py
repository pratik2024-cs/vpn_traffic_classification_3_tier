"""
Country-Specific Model Training, Testing, and Performance Matrix Evaluator
Location: scripts/train_and_evaluate_country.py

Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Methodological Purpose:
Trains InceptionTime on the single-country dataset (matching Experiments 3 and 4 in the paper)
and computes the full performance matrix (Accuracy, Precision, Recall, Macro-F1, Confusion Matrix)
for both Training and Testing splits, comparing them with the paper's Table VII and Table VIII.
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
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.pcap_inspector import APPLICATION_CATEGORY_MAPPING
from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer


# Published author benchmark results from Table VII and Table VIII (for comparison)
PUBLISHED_BENCHMARKS = {
    "Canada": {
        "Category": {"accuracy": 0.942, "f1": 0.942},
        "Application": {"accuracy": 0.896, "f1": 0.893}
    },
    "England": {
        "Category": {"accuracy": 0.956, "f1": 0.949},
        "Application": {"accuracy": 0.910, "f1": 0.909}
    },
    "Japan": {
        "Category": {"accuracy": 0.949, "f1": 0.956},
        "Application": {"accuracy": 0.845, "f1": 0.840}
    }
}


def run_country_evaluation(country: str = "Canada", task: str = "Application", epochs: int = 20, batch_size: int = 64):
    print("=" * 80)
    print(f"EVALUATION: {country.upper()} MODEL - {task.upper()}-LEVEL CLASSIFICATION")
    print(f"Architecture: InceptionTime (Kotak et al., 2025) | Window: m = 60s")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Active Execution Device: {device}")

    # Stage 1: Load pre-extracted TSV files for the specified country
    raw_dir = ROOT_DIR / "data" / "raw_features"
    tsv_files = list(raw_dir.glob(f"{country}_VPN_*.tsv"))
    
    if not tsv_files:
        print(f"[!] No VPN TSV files found for {country} in {raw_dir}. Checking Non_VPN...")
        tsv_files = list(raw_dir.glob(f"{country}_*.tsv"))

    print(f"[+] Loaded {len(tsv_files)} extracted flow captures for {country}.")
    if len(tsv_files) < 3:
        print("[!] Need at least 3 classes to train. Waiting for extraction...")
        return

    constructor = Table3FeatureConstructor()
    class_instances = {}

    print("[*] Building sliding window instances (m = 60s)...")
    for f in tsv_files:
        df_flow = pd.read_csv(f, sep="\t")
        if df_flow.empty or len(df_flow) < 5:
            continue
            
        # Parse application name from filename
        fname = f.name
        app_name = "Unknown"
        for known in sorted(APPLICATION_CATEGORY_MAPPING.keys(), key=len, reverse=True):
            if known.lower() in fname.lower():
                app_name = known
                break
        if app_name == "Unknown":
            continue
            
        # Normalize application naming
        if app_name == "MicrosoftTeams":
            app_name = "Microsoft_teams"
            
        label = app_name if task == "Application" else APPLICATION_CATEGORY_MAPPING.get(app_name, "Other")
        
        inst = constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=2)
        if label not in class_instances:
            class_instances[label] = []
        for itm in inst:
            class_instances[label].append(itm)

    instances = []
    labels = []
    for label, inst_list in class_instances.items():
        inst_arr = np.array(inst_list)
        if len(inst_arr) > 150:
            indices = np.linspace(0, len(inst_arr) - 1, 150, dtype=int)
            inst_arr = inst_arr[indices]
        for item in inst_arr:
            instances.append(item)
            labels.append(label)

    X = np.array(instances, dtype=np.float32)
    y_raw = np.array(labels)
    unique_classes = sorted(list(set(y_raw)))
    class_to_id = {c: i for i, c in enumerate(unique_classes)}
    y = np.array([class_to_id[c] for c in y_raw], dtype=np.int64)

    print(f"[+] Total Instances: {len(X)} across {len(unique_classes)} classes: {unique_classes}")

    # Z-score standardization across features
    mean_vals = np.mean(X, axis=(0, 2), keepdims=True)
    std_vals = np.std(X, axis=(0, 2), keepdims=True)
    std_vals[std_vals == 0.0] = 1.0
    X = (X - mean_vals) / std_vals

    # 80/20 Train/Test Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Further 80/20 train/val split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    print(f"[+] Dataset Split: Train={len(X_tr)} | Validation={len(X_val)} | Test={len(X_test)}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=batch_size, shuffle=False)

    # InceptionTime Model
    model = InceptionTime(
        in_channels=43,
        num_classes=len(unique_classes),
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32
    )

    trainer = Trainer(model, device=device, learning_rate=1e-3)
    print(f"\n[*] Training InceptionTime for {country} ({task}-Level)...")
    history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=6)

    # Evaluate on Train Set
    train_eval_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=False)
    _, tr_acc, tr_f1, y_tr_true, y_tr_pred = trainer.evaluate(train_eval_loader)

    # Evaluate on Test Set
    _, te_acc, te_f1, y_te_true, y_te_pred = trainer.evaluate(test_loader)

    # Performance Matrix & Reports
    print("\n" + "=" * 80)
    print(f"PERFORMANCE MATRIX: {country.upper()} MODEL ({task.upper()}-LEVEL)")
    print("=" * 80)
    print(f"TRAINING METRICS:  Accuracy = {tr_acc * 100:.2f}% | Macro-F1 = {tr_f1:.4f}")
    print(f"TESTING METRICS:   Accuracy = {te_acc * 100:.2f}% | Macro-F1 = {te_f1:.4f}")
    
    pub = PUBLISHED_BENCHMARKS.get(country, {}).get(task, {})
    if pub:
        print(f"PUBLISHED (PAPER): Accuracy = {pub['accuracy'] * 100:.2f}% | Macro-F1 = {pub['f1']:.4f}")
        diff = (te_acc - pub['accuracy']) * 100.0
        print(f"ACCURACY DELTA:    {diff:+.2f}%")
    print("-" * 80)

    # Per-Class Precision, Recall, F1
    print("\n--- PER-CLASS TEST PERFORMANCE ---")
    report = classification_report(y_te_true, y_te_pred, target_names=unique_classes, output_dict=True, zero_division=0)
    print(f"{'Class Name':22s} | {'Precision':10s} | {'Recall':10s} | {'F1-Score':10s} | {'Support':8s}")
    print("-" * 70)
    for c in unique_classes:
        metrics = report.get(c, {})
        p = metrics.get('precision', 0.0)
        r = metrics.get('recall', 0.0)
        f = metrics.get('f1-score', 0.0)
        s = metrics.get('support', 0)
        print(f"{str(c):22s} | {p*100:8.2f}%  | {r*100:8.2f}%  | {f:8.4f}   | {int(s):5d}")

    # Confusion Matrix
    cm = confusion_matrix(y_te_true, y_te_pred)
    print("\n--- CONFUSION MATRIX ---")
    print(f"Classes: {unique_classes}")
    print(cm)
    print("=" * 80)

    # Save Results
    results_dir = ROOT_DIR / "results" / "country_models"
    results_dir.mkdir(parents=True, exist_ok=True)
    res_payload = {
        "country": country,
        "task": task,
        "training": {"accuracy": float(tr_acc), "macro_f1": float(tr_f1)},
        "testing": {"accuracy": float(te_acc), "macro_f1": float(te_f1)},
        "published_paper": pub,
        "per_class": report,
        "confusion_matrix": cm.tolist(),
        "classes": unique_classes
    }
    with open(results_dir / f"{country.lower()}_{task.lower()}_matrix.json", "w") as f:
        json.dump(res_payload, f, indent=2)
    print(f"\n[+] Saved detailed matrix to: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate single-country model")
    parser.add_argument("--country", type=str, default="Canada", choices=["Canada", "England", "Japan"])
    parser.add_argument("--task", type=str, default="Application", choices=["Application", "Category"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    run_country_evaluation(
        country=args.country,
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
