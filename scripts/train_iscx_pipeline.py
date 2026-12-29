"""
ISCX VPN-nonVPN Dataset Training Pipeline
Location: scripts/train_iscx_pipeline.py

Dataset Source:
  VPN PCAPs  : C:/Users/anilh/Downloads/VPN-PCAPS-01/     (14 files, 764 MB)
  NonVPN PCAPs: C:/Users/anilh/Downloads/NonVPN-PCAPs-01/ (23 files, 1023 MB)

Folder Layout (STRICTLY SEPARATE):
  data/iscx/
    vpn/
      tsv/            <- Raw TShark-extracted flows per VPN PCAP
      features.npz    <- (43, 60) feature windows for VPN set
    nonvpn/
      tsv/            <- Raw TShark-extracted flows per NonVPN PCAP
      features.npz    <- (43, 60) feature windows for NonVPN set

  results/iscx/
    binary/
      iscx_binary_vpn_model.pt
      iscx_binary_metrics.json
      binary_normalization.npz
      cam_*.png
    app_detection/
      iscx_app_model.pt
      iscx_app_metrics.json
      app_normalization.npz
      cam_*.png

Tasks:
  Task A - Extract VPN PCAP flows -> data/iscx/vpn/tsv/
  Task B - Extract NonVPN PCAP flows -> data/iscx/nonvpn/tsv/
  Task C - Construct feature matrices separately per side
  Task D - Train Binary VPN vs Non-VPN model on ALL data combined
  Task E - Train Application Detection model on VPN data ONLY (7 classes)
  Task F - Evaluate both models + generate 1D-CAM explainability plots
"""

import sys
import os
import re
import json
import time
import subprocess
import argparse
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer
from src.evaluation.evaluator import ClassificationEvaluator
from src.explainability.cam_explainer import InceptionTimeExplainer

# =========================================================================
# CONFIGURATION — ISCX filename → canonical application + category mapping
# =========================================================================

# Canonical label maps (applied via substring matching on lowercase filename stem)
VPN_FILE_MAP = {
    "vpn_aim_chat":        ("AIM_Chat",        "Chat"),
    "vpn_bittorrent":      ("BitTorrent",       "FileTransfer"),
    "vpn_email":           ("Email",            "Email"),
    "vpn_facebook_audio":  ("Facebook_Audio",   "VoIP"),
    "vpn_facebook_chat":   ("Facebook_Chat",    "Chat"),
    "vpn_ftps":            ("FTPS",             "FileTransfer"),
    "vpn_hangouts_audio":  ("Hangouts_Audio",   "VoIP"),
    "vpn_hangouts_chat":   ("Hangouts_Chat",    "Chat"),
}

NONVPN_FILE_MAP = {
    "aim_chat":         ("AIM_Chat",        "Chat"),
    "aimchat":          ("AIM_Chat",        "Chat"),
    "email":            ("Email",           "Email"),
    "facebook_audio":   ("Facebook_Audio",  "VoIP"),
    "facebook_chat":    ("Facebook_Chat",   "Chat"),
    "facebookchat":     ("Facebook_Chat",   "Chat"),
    "facebook_video":   ("Facebook_Video",  "Video"),
}

VPN_PCAP_DIR   = Path(r"C:/Users/anilh/Downloads/VPN-PCAPS-01")
NONVPN_PCAP_DIR = Path(r"C:/Users/anilh/Downloads/NonVPN-PCAPs-01")

DATA_ISCX_VPN    = ROOT_DIR / "data" / "iscx" / "vpn"
DATA_ISCX_NONVPN = ROOT_DIR / "data" / "iscx" / "nonvpn"
RESULTS_BINARY   = ROOT_DIR / "results" / "iscx" / "binary"
RESULTS_APP      = ROOT_DIR / "results" / "iscx" / "app_detection"

WINDOW_SECONDS = 60
SLIDE_STEP     = 1
MAX_INSTANCES_PER_FILE = 300  # Cap per file to avoid bittorrent / facebook_video dominating

# =========================================================================
# HELPER FUNCTIONS
# =========================================================================

def resolve_label(filename_stem: str, label_map: dict):
    """Resolves canonical (app, category) from a filename stem via substring match."""
    name_lower = filename_stem.lower()
    # Sort by key length descending so more specific keys match first
    for key in sorted(label_map.keys(), key=len, reverse=True):
        if name_lower.startswith(key):
            return label_map[key]
    return None


def extract_flow_tshark(pcap_path: Path, out_tsv: Path) -> pd.DataFrame:
    """
    Runs TShark on pcap_path, extracts all TCP/UDP packets, identifies the dominant
    bidirectional flow, and returns a cleaned DataFrame with columns:
    [timestamp, packet_size, direction].

    Cache strategy: saves the PROCESSED (renamed + direction-assigned) output so that
    both direct reads and this function always see the canonical column names.
    """
    PROCESSED_COLS = {"timestamp", "packet_size", "direction"}

    if out_tsv.exists():
        df_cached = pd.read_csv(out_tsv, sep="\t", dtype=str)
        # If the cached file already has processed columns, return it directly
        if PROCESSED_COLS.issubset(set(df_cached.columns)):
            df_cached["timestamp"]   = pd.to_numeric(df_cached["timestamp"],   errors="coerce")
            df_cached["packet_size"] = pd.to_numeric(df_cached["packet_size"], errors="coerce")
            df_cached["direction"]   = pd.to_numeric(df_cached["direction"],   errors="coerce")
            df_cached.dropna(subset=["timestamp", "packet_size"], inplace=True)
            print(f"    [cached] {out_tsv.name} ({len(df_cached)} rows)")
            return df_cached[["timestamp", "packet_size", "direction"]].reset_index(drop=True)
        # Otherwise it's a raw TShark TSV — fall through to process it
        raw_df = df_cached
    else:
        cmd = [
            "tshark",
            "-r", str(pcap_path),
            "-Y", "tcp or udp",
            "-T", "fields",
            "-e", "frame.time_epoch",
            "-e", "ip.src",
            "-e", "ip.dst",
            "-e", "tcp.srcport",
            "-e", "tcp.dstport",
            "-e", "udp.srcport",
            "-e", "udp.dstport",
            "-e", "ip.proto",
            "-e", "frame.len",
            "-E", "separator=\t",
            "-E", "header=y",
            "-E", "occurrence=f"
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
        except subprocess.TimeoutExpired:
            print(f"    [!] TShark timed out on {pcap_path.name}, skipping.")
            return pd.DataFrame()
        except subprocess.CalledProcessError as e:
            print(f"    [!] TShark error on {pcap_path.name}: {e.stderr[:200]}")
            return pd.DataFrame()

        raw_df = pd.read_csv(StringIO(result.stdout), sep="\t", dtype=str)
        if raw_df.empty:
            return pd.DataFrame()

    # --- Rename raw TShark column names to canonical names ---
    raw_df.rename(columns={
        "frame.time_epoch": "timestamp",
        "frame.len":        "packet_size",
        "ip.src":           "src_ip",
        "ip.dst":           "dst_ip",
        "ip.proto":         "proto"
    }, inplace=True)

    # Merge TCP and UDP port columns
    if "tcp.srcport" in raw_df.columns or "udp.srcport" in raw_df.columns:
        raw_df["src_port"] = raw_df.get("tcp.srcport", pd.Series(dtype=str)).fillna(
                             raw_df.get("udp.srcport", pd.Series(dtype=str))).fillna("0")
        raw_df["dst_port"] = raw_df.get("tcp.dstport", pd.Series(dtype=str)).fillna(
                             raw_df.get("udp.dstport", pd.Series(dtype=str))).fillna("0")
        for col in ["tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport"]:
            if col in raw_df.columns:
                raw_df.drop(columns=[col], inplace=True)
    else:
        # Already processed in a prior run that didn't yet have direction
        if "src_port" not in raw_df.columns:
            raw_df["src_port"] = "0"
        if "dst_port" not in raw_df.columns:
            raw_df["dst_port"] = "0"

    raw_df["timestamp"]   = pd.to_numeric(raw_df["timestamp"],   errors="coerce")
    raw_df["packet_size"] = pd.to_numeric(raw_df["packet_size"], errors="coerce")
    raw_df.dropna(subset=["timestamp", "packet_size"], inplace=True)
    raw_df.sort_values("timestamp", inplace=True)

    if raw_df.empty:
        return pd.DataFrame()

    # --- Identify dominant bidirectional flow by byte volume ---
    flow_bytes = {}
    flow_keys  = []
    for _, row in raw_df.iterrows():
        ea = (str(row.get("src_ip", "")), str(row.get("src_port", "0")))
        eb = (str(row.get("dst_ip", "")), str(row.get("dst_port", "0")))
        proto = str(row.get("proto", "6"))
        key = (min(ea, eb), max(ea, eb), proto)
        flow_keys.append(key)
        flow_bytes[key] = flow_bytes.get(key, 0) + row["packet_size"]

    best_key = max(flow_bytes, key=lambda k: flow_bytes[k])
    raw_df["_flow_key"] = flow_keys
    df = raw_df[raw_df["_flow_key"] == best_key].copy()
    df.drop(columns=["_flow_key"], inplace=True)

    client_ip   = str(df.iloc[0].get("src_ip", ""))
    client_port = str(df.iloc[0].get("src_port", "0"))
    df["direction"] = np.where(
        (df.get("src_ip", "").astype(str) == client_ip) &
        (df.get("src_port", "").astype(str) == client_port),
        1, -1
    )

    out_df = df[["timestamp", "packet_size", "direction"]].reset_index(drop=True)

    # --- Save PROCESSED output (overwrite raw cache with clean columns) ---
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_tsv, sep="\t", index=False)

    return out_df


def extract_all_flows(pcap_dir: Path, label_map: dict, tsv_dir: Path):
    """
    Processes every PCAP/PCAPNG in pcap_dir.
    Saves one TSV per file into tsv_dir/<stem>.tsv
    Returns list of dicts: {pcap, stem, tsv_path, app, category}
    """
    tsv_dir.mkdir(parents=True, exist_ok=True)
    records = []
    pcap_files = sorted(list(pcap_dir.glob("*.pcap")) + list(pcap_dir.glob("*.pcapng")))

    for pcap in pcap_files:
        result = resolve_label(pcap.stem, label_map)
        if result is None:
            print(f"  [SKIP] No label mapping for: {pcap.name}")
            continue
        app, category = result
        tsv_path = tsv_dir / f"{pcap.stem}.tsv"
        records.append({
            "pcap": pcap,
            "stem": pcap.stem,
            "tsv_path": tsv_path,
            "app": app,
            "category": category
        })
        print(f"  [{app:<20}] -> {pcap.name:<35} ({pcap.stat().st_size/1e6:.1f} MB)")

    return records


def build_feature_windows(records: list, vpn_label: str, window_s: int, slide_s: int, max_per_file: int):
    """
    For each record, calls extract_flow_tshark (which handles column renaming correctly
    for both cached and fresh TSVs), constructs sliding-window feature matrices,
    and collects them into lists.
    Returns: (X_list, y_app_list, y_cat_list, y_vpn_list)
    """
    constructor = Table3FeatureConstructor()
    X_list, y_app_list, y_cat_list, y_vpn_list = [], [], [], []

    for rec in records:
        tsv_path = rec["tsv_path"]
        pcap_path = rec["pcap"]

        # Always go through extract_flow_tshark — it guarantees canonical columns
        # [timestamp, packet_size, direction] whether loading cached or fresh.
        df = extract_flow_tshark(pcap_path, tsv_path)
        if df.empty or len(df) < 5:
            print(f"  [!] Too few packets from {pcap_path.name}, skipping.")
            continue

        # Strict 60s windows ONLY — no fallback to shorter sizes.
        # Files too small for even one 60s window are noted and skipped.
        # This guarantees ALL instances have identical shape (43, window_s).
        instances = constructor.construct_sliding_windows(
            df, window_seconds=window_s, slide_step_seconds=slide_s
        )

        # Hard filter: discard any instance whose time axis != window_s
        expected_shape = (43, window_s)
        valid = [inst for inst in instances if inst.shape == expected_shape]
        if len(valid) == 0:
            print(f"  [!] No valid {window_s}s windows from {pcap_path.name} "
                  f"(capture too short: {len(df)} packets), skipping.")
            continue
        instances = np.array(valid, dtype=np.float32)

        # Cap instances per file to prevent large files from dominating
        if len(instances) > max_per_file:
            idx = np.linspace(0, len(instances) - 1, max_per_file, dtype=int)
            instances = instances[idx]

        for inst in instances:
            X_list.append(inst)
            y_app_list.append(rec["app"])
            y_cat_list.append(rec["category"])
            y_vpn_list.append(vpn_label)

        print(f"  [{rec['app']:<20}] {tsv_path.name:<40} -> {len(instances)} windows")

    return X_list, y_app_list, y_cat_list, y_vpn_list


def plot_cam(explainer, instance_tensor, class_name, save_path: Path, title: str):
    """Generates and saves a 1D-CAM heatmap for a given instance."""
    try:
        exp = explainer.explain_instance(instance_tensor)
        fig, axes = plt.subplots(2, 1, figsize=(12, 5))

        # Top: CAM heatmap
        cam = np.array(exp["temporal_cam"])
        t = np.arange(len(cam))
        axes[0].bar(t, cam, color=plt.cm.RdYlGn(cam), edgecolor="none", width=0.9)
        axes[0].set_xlim(-0.5, len(cam) - 0.5)
        axes[0].set_ylabel("Activation Weight")
        axes[0].set_title(f"1D-CAM — {title}\nPredicted: {exp['predicted_class']} ({exp['confidence']*100:.1f}% confidence)")
        axes[0].set_xticks([])

        # Bottom: top feature importances
        feat_names  = [f["feature"] for f in exp["top_features"][:8]]
        feat_scores = [f["importance_percent"] for f in exp["top_features"][:8]]
        axes[1].barh(feat_names[::-1], feat_scores[::-1], color="#0284C7")
        axes[1].set_xlabel("Feature Importance (%)")
        axes[1].set_title("Top Contributing Features (Table III)")

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
        plt.close()
        print(f"    [CAM saved] {save_path.name}")
    except Exception as e:
        print(f"    [!] CAM generation failed for {class_name}: {e}")


def print_metrics_table(report_dict: dict, class_names: list, title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(f"  {'Class':<22} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print(f"  {'-'*62}")
    for cls in class_names:
        if cls in report_dict:
            r = report_dict[cls]
            print(f"  {cls:<22} {r['precision']*100:>9.2f}% {r['recall']*100:>9.2f}% {r['f1-score']:>10.4f} {int(r['support']):>10}")
    print(f"  {'-'*62}")
    ma = report_dict.get("macro avg", {})
    print(f"  {'MACRO AVG':<22} {ma.get('precision',0)*100:>9.2f}% {ma.get('recall',0)*100:>9.2f}% {ma.get('f1-score',0):>10.4f} {int(ma.get('support',0)):>10}")
    print(f"{'='*70}\n")


# =========================================================================
# MAIN PIPELINE
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="ISCX VPN-nonVPN Training Pipeline")
    parser.add_argument("--epochs",      type=int, default=100)
    parser.add_argument("--batch-size",  type=int, default=32)
    parser.add_argument("--skip-extract", action="store_true", help="Skip TShark extraction if TSVs already exist")
    parser.add_argument("--skip-binary",  action="store_true", help="Skip binary VPN training if model and metrics exist")
    args = parser.parse_args()

    t_start = time.time()

    # ===========================================================
    # PHASE 1: TSHARK EXTRACTION  (SEPARATE FOLDERS)
    # ===========================================================
    print("\n" + "="*70)
    print("PHASE 1A: EXTRACTING FLOWS FROM VPN PCAPs")
    print(f"  Source : {VPN_PCAP_DIR}")
    print(f"  TSVs   -> {DATA_ISCX_VPN / 'tsv'}")
    print("="*70)
    vpn_records = extract_all_flows(VPN_PCAP_DIR, VPN_FILE_MAP, DATA_ISCX_VPN / "tsv")

    if not args.skip_extract:
        print("\n  Running TShark extractions for VPN PCAPs...")
        for rec in vpn_records:
            print(f"  -> Extracting: {rec['pcap'].name}")
            extract_flow_tshark(rec["pcap"], rec["tsv_path"])
    else:
        print("  [skip-extract] Reusing cached VPN TSVs.")

    print("\n" + "="*70)
    print("PHASE 1B: EXTRACTING FLOWS FROM NonVPN PCAPs")
    print(f"  Source : {NONVPN_PCAP_DIR}")
    print(f"  TSVs   -> {DATA_ISCX_NONVPN / 'tsv'}")
    print("="*70)
    nonvpn_records = extract_all_flows(NONVPN_PCAP_DIR, NONVPN_FILE_MAP, DATA_ISCX_NONVPN / "tsv")

    if not args.skip_extract:
        print("\n  Running TShark extractions for NonVPN PCAPs...")
        for rec in nonvpn_records:
            print(f"  -> Extracting: {rec['pcap'].name}")
            extract_flow_tshark(rec["pcap"], rec["tsv_path"])
    else:
        print("  [skip-extract] Reusing cached NonVPN TSVs.")

    # ===========================================================
    # PHASE 2: FEATURE CONSTRUCTION (SEPARATE NPZ PER SIDE)
    # ===========================================================
    print("\n" + "="*70)
    print("PHASE 2A: CONSTRUCTING FEATURE WINDOWS — VPN SIDE")
    print(f"  Output -> {DATA_ISCX_VPN / 'features.npz'}")
    print("="*70)

    vpn_feat_cache = DATA_ISCX_VPN / "features.npz"
    if vpn_feat_cache.exists():
        print("  [cached] Loading VPN feature cache.")
        vpn_data = np.load(vpn_feat_cache, allow_pickle=True)
        X_vpn       = vpn_data["X"]
        y_vpn_app   = vpn_data["y_app"]
        y_vpn_cat   = vpn_data["y_cat"]
        y_vpn_label = vpn_data["y_vpn"]
    else:
        X_vpn_list, y_vpn_app_l, y_vpn_cat_l, y_vpn_label_l = build_feature_windows(
            vpn_records, "VPN", WINDOW_SECONDS, SLIDE_STEP, MAX_INSTANCES_PER_FILE
        )
        X_vpn       = np.array(X_vpn_list,   dtype=np.float32)
        y_vpn_app   = np.array(y_vpn_app_l)
        y_vpn_cat   = np.array(y_vpn_cat_l)
        y_vpn_label = np.array(y_vpn_label_l)
        DATA_ISCX_VPN.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(vpn_feat_cache, X=X_vpn, y_app=y_vpn_app, y_cat=y_vpn_cat, y_vpn=y_vpn_label)
        print(f"  [saved] {vpn_feat_cache}")

    print(f"\n  VPN Feature Matrix shape : {X_vpn.shape}")
    uniq_vpn_apps, vpn_app_counts = np.unique(y_vpn_app, return_counts=True)
    print(f"  VPN Application Classes  : {dict(zip(uniq_vpn_apps, vpn_app_counts))}")

    print("\n" + "="*70)
    print("PHASE 2B: CONSTRUCTING FEATURE WINDOWS — NonVPN SIDE")
    print(f"  Output -> {DATA_ISCX_NONVPN / 'features.npz'}")
    print("="*70)

    nonvpn_feat_cache = DATA_ISCX_NONVPN / "features.npz"
    if nonvpn_feat_cache.exists():
        print("  [cached] Loading NonVPN feature cache.")
        nv_data      = np.load(nonvpn_feat_cache, allow_pickle=True)
        X_nonvpn     = nv_data["X"]
        y_nonvpn_app = nv_data["y_app"]
        y_nonvpn_cat = nv_data["y_cat"]
        y_nonvpn_lbl = nv_data["y_vpn"]
    else:
        X_nv_list, y_nv_app_l, y_nv_cat_l, y_nv_lbl_l = build_feature_windows(
            nonvpn_records, "Non_VPN", WINDOW_SECONDS, SLIDE_STEP, MAX_INSTANCES_PER_FILE
        )
        X_nonvpn     = np.array(X_nv_list,  dtype=np.float32)
        y_nonvpn_app = np.array(y_nv_app_l)
        y_nonvpn_cat = np.array(y_nv_cat_l)
        y_nonvpn_lbl = np.array(y_nv_lbl_l)
        DATA_ISCX_NONVPN.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(nonvpn_feat_cache, X=X_nonvpn, y_app=y_nonvpn_app, y_cat=y_nonvpn_cat, y_vpn=y_nonvpn_lbl)
        print(f"  [saved] {nonvpn_feat_cache}")

    print(f"\n  NonVPN Feature Matrix shape : {X_nonvpn.shape}")
    uniq_nv_apps, nv_app_counts = np.unique(y_nonvpn_app, return_counts=True)
    print(f"  NonVPN Application Classes  : {dict(zip(uniq_nv_apps, nv_app_counts))}")

    # ===========================================================
    # PHASE 3: DATASET ASSEMBLY FOR BINARY MODEL
    # ===========================================================
    print("\n" + "="*70)
    print("PHASE 3: COMBINING VPN + NonVPN FOR BINARY CLASSIFIER")
    print("="*70)

    X_all   = np.concatenate([X_vpn, X_nonvpn], axis=0)
    y_bin   = np.concatenate([y_vpn_label, y_nonvpn_lbl], axis=0)

    # Z-score normalization using FULL dataset stats
    mean_bin = np.mean(X_all, axis=(0, 2), keepdims=True)
    std_bin  = np.std( X_all, axis=(0, 2), keepdims=True)
    std_bin[std_bin == 0] = 1.0
    X_all_norm = (X_all - mean_bin) / std_bin

    bin_classes   = ["Non_VPN", "VPN"]
    bin_class_map = {c: i for i, c in enumerate(bin_classes)}
    y_bin_ids     = np.array([bin_class_map[l] for l in y_bin], dtype=np.int64)

    n_vpn    = int((y_bin == "VPN").sum())
    n_nonvpn = int((y_bin == "Non_VPN").sum())
    print(f"  Total instances : {len(X_all_norm)}")
    print(f"  VPN             : {n_vpn}")
    print(f"  Non_VPN         : {n_nonvpn}")

    # Stratified 80/10/10 split
    X_tr_v, X_test_bin, y_tr_v, y_test_bin = train_test_split(
        X_all_norm, y_bin_ids, test_size=0.10, random_state=42, stratify=y_bin_ids
    )
    X_tr_bin, X_val_bin, y_tr_bin, y_val_bin = train_test_split(
        X_tr_v, y_tr_v, test_size=0.111, random_state=42, stratify=y_tr_v  # ~10% of total
    )
    print(f"\n  Binary split -> Train: {len(X_tr_bin)} | Val: {len(X_val_bin)} | Test: {len(X_test_bin)}")

    # Save normalization stats for inference
    RESULTS_BINARY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RESULTS_BINARY / "binary_normalization.npz",
        mean=mean_bin, std=std_bin, classes=np.array(bin_classes)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    def make_loader(X, y, shuffle=False):
        return DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=args.batch_size, shuffle=shuffle, num_workers=0
        )

    bin_metrics_file = RESULTS_BINARY / "iscx_binary_metrics.json"
    bin_model_file = RESULTS_BINARY / "iscx_binary_vpn_model.pt"

    if args.skip_binary and bin_metrics_file.exists() and bin_model_file.exists():
        print("\n" + "="*70)
        print("PHASE 4A: BINARY VPN vs Non-VPN (REUSING TRAINED MODEL)")
        print(f"  Loading checkpoint -> {bin_model_file}")
        print("="*70)
        with open(bin_metrics_file, "r") as f:
            bin_metrics = json.load(f)
        acc_bin = bin_metrics["accuracy"]
        f1_bin = bin_metrics["macro_f1"]
        targets_bin = [0] * bin_metrics["test_instances"]
        print_metrics_table(bin_metrics["detailed_report"], bin_classes, "BINARY VPN DETECTION — Test Set Performance (Loaded)")
        print(f"  Overall Accuracy : {acc_bin*100:.2f}%")
        print(f"  Macro F1-Score   : {f1_bin:.4f}")
    else:
        # ===========================================================
        # PHASE 4A: TRAIN BINARY VPN CLASSIFIER
        # ===========================================================
        print("\n" + "="*70)
        print("PHASE 4A: TRAINING InceptionTime — BINARY VPN vs Non-VPN")
        print(f"  Model checkpoint -> {RESULTS_BINARY / 'iscx_binary_vpn_model.pt'}")
        print("="*70)

        tr_bin_ldr  = make_loader(X_tr_bin,   y_tr_bin,  shuffle=True)
        val_bin_ldr = make_loader(X_val_bin,  y_val_bin)
        tst_bin_ldr = make_loader(X_test_bin, y_test_bin)

        model_bin = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32, kernel_sizes=[9, 19, 39])
        trainer_bin = Trainer(model_bin, device=device, learning_rate=1e-3)
        trainer_bin.fit(tr_bin_ldr, val_bin_ldr, epochs=args.epochs, patience=10)

        _, _, _, targets_bin, preds_bin = trainer_bin.evaluate(tst_bin_ldr)
        report_bin = classification_report(targets_bin, preds_bin, target_names=bin_classes, output_dict=True, zero_division=0)
        cm_bin     = confusion_matrix(targets_bin, preds_bin).tolist()
        acc_bin    = accuracy_score(targets_bin, preds_bin)
        f1_bin     = f1_score(targets_bin, preds_bin, average="macro", zero_division=0)

        bin_metrics = {
            "dataset": "ISCX VPN-nonVPN",
            "test_instances": len(targets_bin),
            "accuracy": acc_bin,
            "macro_f1": f1_bin,
            "detailed_report": report_bin,
            "confusion_matrix": cm_bin,
            "class_names": bin_classes
        }
        with open(RESULTS_BINARY / "iscx_binary_metrics.json", "w") as f:
            json.dump(bin_metrics, f, indent=2)
        torch.save(model_bin.state_dict(), RESULTS_BINARY / "iscx_binary_vpn_model.pt")
        print_metrics_table(report_bin, bin_classes, "BINARY VPN DETECTION — Test Set Performance")
        print(f"  Overall Accuracy : {acc_bin*100:.2f}%")
        print(f"  Macro F1-Score   : {f1_bin:.4f}")

        # CAM plots for Binary model
        print("\n  Generating 1D-CAM explanations for Binary VPN model...")
        explainer_bin = InceptionTimeExplainer(model_bin, bin_classes, device=device)
        for cls_name in bin_classes:
            cls_id = bin_class_map[cls_name]
            idxs = np.where(y_test_bin == cls_id)[0]
            if len(idxs) > 0:
                sample = torch.from_numpy(X_test_bin[idxs[0]])
                save_path = RESULTS_BINARY / f"cam_{cls_name}.png"
                plot_cam(explainer_bin, sample, cls_name, save_path, f"Binary VPN — {cls_name}")

    # ===========================================================
    # PHASE 3B: DATASET ASSEMBLY FOR APP DETECTION (VPN ONLY)
    # ===========================================================
    print("\n" + "="*70)
    print("PHASE 3B: ASSEMBLING APPLICATION DETECTION DATASET (VPN ONLY)")
    print("="*70)

    # Filter out classes with too few instances (< 10) for stratified splitting & meaningful learning
    u_cls, u_cnts = np.unique(y_vpn_app, return_counts=True)
    cnt_dict = dict(zip(u_cls, u_cnts))
    valid_classes = [c for c, count in cnt_dict.items() if count >= 10]
    dropped_classes = [c for c, count in cnt_dict.items() if count < 10]
    if dropped_classes:
        print(f"  [Note] Dropping sparse classes (< 10 windows): {[(c, int(cnt_dict[c])) for c in dropped_classes]}")
        valid_mask = np.isin(y_vpn_app, valid_classes)
        X_vpn_app_use = X_vpn[valid_mask]
        y_vpn_app_use = y_vpn_app[valid_mask]
    else:
        X_vpn_app_use = X_vpn
        y_vpn_app_use = y_vpn_app

    unique_apps = sorted(list(set(y_vpn_app_use)))
    app_class_map = {c: i for i, c in enumerate(unique_apps)}
    y_app_ids = np.array([app_class_map[a] for a in y_vpn_app_use], dtype=np.int64)

    X_tr_av, X_test_app, y_tr_av, y_test_app = train_test_split(
        X_vpn_app_use, y_app_ids, test_size=0.10, random_state=42, stratify=y_app_ids
    )
    X_tr_app, X_val_app, y_tr_app, y_val_app = train_test_split(
        X_tr_av, y_tr_av, test_size=0.111, random_state=42, stratify=y_tr_av
    )

    # Compute normalization on training split only
    mean_app = np.mean(X_tr_app, axis=(0, 2), keepdims=True)
    std_app  = np.std( X_tr_app, axis=(0, 2), keepdims=True)
    std_app[std_app == 0] = 1.0

    X_tr_app_n  = (X_tr_app  - mean_app) / std_app
    X_val_app_n = (X_val_app - mean_app) / std_app
    X_tst_app_n = (X_test_app - mean_app) / std_app

    print(f"  App classes     : {unique_apps}")
    print(f"  Class dist      : {dict(zip(*np.unique(y_vpn_app_use, return_counts=True)))}")
    print(f"  App split -> Train: {len(X_tr_app_n)} | Val: {len(X_val_app_n)} | Test: {len(X_tst_app_n)}")

    RESULTS_APP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RESULTS_APP / "app_normalization.npz",
        mean=mean_app, std=std_app, classes=np.array(unique_apps)
    )

    # ===========================================================
    # PHASE 4B: TRAIN APPLICATION DETECTION MODEL
    # ===========================================================
    print("\n" + "="*70)
    print("PHASE 4B: TRAINING InceptionTime — APPLICATION DETECTION (VPN ONLY)")
    print(f"  Model checkpoint -> {RESULTS_APP / 'iscx_app_model.pt'}")
    print("="*70)

    tr_app_ldr  = make_loader(X_tr_app_n,  y_tr_app,  shuffle=True)
    val_app_ldr = make_loader(X_val_app_n, y_val_app)
    tst_app_ldr = make_loader(X_tst_app_n, y_test_app)

    model_app = InceptionTime(
        in_channels=43,
        num_classes=len(unique_apps),
        num_blocks=2, depth_per_block=3,
        nb_filters=32, kernel_sizes=[9, 19, 39]
    )
    trainer_app = Trainer(model_app, device=device, learning_rate=1e-3)
    trainer_app.fit(tr_app_ldr, val_app_ldr, epochs=args.epochs, patience=10)

    _, _, _, targets_app, preds_app = trainer_app.evaluate(tst_app_ldr)
    report_app = classification_report(targets_app, preds_app, target_names=unique_apps, output_dict=True, zero_division=0)
    cm_app     = confusion_matrix(targets_app, preds_app).tolist()
    acc_app    = accuracy_score(targets_app, preds_app)
    f1_app     = f1_score(targets_app, preds_app, average="macro", zero_division=0)

    app_metrics = {
        "dataset": "ISCX VPN-nonVPN (VPN files only)",
        "test_instances": len(targets_app),
        "accuracy": acc_app,
        "macro_f1": f1_app,
        "detailed_report": report_app,
        "confusion_matrix": cm_app,
        "class_names": unique_apps
    }
    with open(RESULTS_APP / "iscx_app_metrics.json", "w") as f:
        json.dump(app_metrics, f, indent=2)
    torch.save(model_app.state_dict(), RESULTS_APP / "iscx_app_model.pt")

    print_metrics_table(report_app, unique_apps, "APPLICATION DETECTION — Test Set Performance (VPN Traffic Only)")
    print(f"  Overall Accuracy : {acc_app*100:.2f}%")
    print(f"  Macro F1-Score   : {f1_app:.4f}")

    # CAM plots for App model
    print("\n  Generating 1D-CAM explanations for Application Detection model...")
    explainer_app = InceptionTimeExplainer(model_app, unique_apps, device=device)
    for cls_name in unique_apps:
        cls_id = app_class_map[cls_name]
        idxs = np.where(y_test_app == cls_id)[0]
        if len(idxs) > 0:
            sample = torch.from_numpy(X_tst_app_n[idxs[0]])
            save_path = RESULTS_APP / f"cam_{cls_name}.png"
            plot_cam(explainer_app, sample, cls_name, save_path, f"App Detection — {cls_name}")

    # ===========================================================
    # FINAL SUMMARY
    # ===========================================================
    elapsed = time.time() - t_start
    print("\n" + "="*70)
    print("  ISCX PIPELINE COMPLETE")
    print("="*70)
    print(f"  Total time             : {elapsed/60:.1f} minutes")
    print(f"\n  [Binary VPN Classifier]")
    print(f"    Accuracy             : {acc_bin*100:.2f}%")
    print(f"    Macro F1             : {f1_bin:.4f}")
    print(f"    Test Instances       : {len(targets_bin)}")
    print(f"    Checkpoint           : {RESULTS_BINARY / 'iscx_binary_vpn_model.pt'}")
    print(f"    Metrics JSON         : {RESULTS_BINARY / 'iscx_binary_metrics.json'}")
    print(f"\n  [Application Detection (VPN Only)]")
    print(f"    Accuracy             : {acc_app*100:.2f}%")
    print(f"    Macro F1             : {f1_app:.4f}")
    print(f"    Classes              : {unique_apps}")
    print(f"    Test Instances       : {len(targets_app)}")
    print(f"    Checkpoint           : {RESULTS_APP / 'iscx_app_model.pt'}")
    print(f"    Metrics JSON         : {RESULTS_APP / 'iscx_app_metrics.json'}")
    print("\n  Folder structure:")
    print(f"    data/iscx/vpn/tsv/          <- {len(vpn_records)} VPN TSV files")
    print(f"    data/iscx/vpn/features.npz  <- VPN feature matrix ({X_vpn.shape})")
    print(f"    data/iscx/nonvpn/tsv/       <- {len(nonvpn_records)} NonVPN TSV files")
    print(f"    data/iscx/nonvpn/features.npz <- NonVPN feature matrix ({X_nonvpn.shape})")
    print(f"    results/iscx/binary/        <- Binary VPN model + CAM plots")
    print(f"    results/iscx/app_detection/ <- App detection model + CAM plots")
    print("="*70)


if __name__ == "__main__":
    main()
