# This is Rule based + Heularstic model checkout
"""
Realistic Zero-Leakage Benchmark Evaluator
Location: scripts/evaluate_realistic_benchmarks.py

Eliminates all forms of data leakage and misleading metrics:
1. Temporal-Overlap Leakage Removal: Uses chronological block-disjoint splits
   with a strict 60-second purge buffer between Train / Validation / Test.
2. Duplicate File Removal: Deduplicates identical PCAP-derived TSV files (e.g. ISCX 1a/1b).
3. Normalization Leakage Removal: Computes Z-score mean/std strictly on Train splits only.
4. Multi-File Real-World Suite: Evaluates TieredClassifier (Tier 1 + Tier 2 + InceptionTime)
   across ALL local captures with calibrated Softmax Confidence (not 1-window vote %).
5. Trains & evaluates Application Identification using BOTH VPN and Non-VPN traffic.
"""

import sys
import os
import json
import time
import glob
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.features.feature_constructor import Table3FeatureConstructor
from src.models.inception_time import InceptionTime
from src.training.trainer import Trainer
from src.data.pcap_inspector import APPLICATION_CATEGORY_MAPPING
from src.pipeline.tiered_classifier import TieredClassifier


def split_flow_chronological_disjoint(
    df_flow: pd.DataFrame,
    constructor: Table3FeatureConstructor,
    window_seconds: int = 60,
    purge_gap_seconds: int = 60,
    slide_step: int = 10,
    max_train: int = 80,
    max_val: int = 20,
    max_test: int = 25
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits a single flow dataframe into strictly non-overlapping chronological blocks
    separated by `purge_gap_seconds` so ZERO packets or seconds overlap between splits.
    """
    empty = np.empty((0, 43, window_seconds), dtype=np.float32)
    if df_flow.empty or len(df_flow) < 20:
        return empty, empty, empty

    t_start = float(df_flow["timestamp"].iloc[0])
    t_end = float(df_flow["timestamp"].iloc[-1])
    total_dur = t_end - t_start

    # Need enough duration for Train (>=60s) + gap + Val (>=60s) + gap + Test (>=60s)
    if total_dur < (3 * window_seconds + 2 * purge_gap_seconds):
        return empty, empty, empty

    train_end = t_start + 0.65 * total_dur - purge_gap_seconds
    val_start = t_start + 0.65 * total_dur
    val_end = t_start + 0.80 * total_dur - purge_gap_seconds
    test_start = t_start + 0.80 * total_dur

    df_tr = df_flow[df_flow["timestamp"] < train_end]
    df_va = df_flow[(df_flow["timestamp"] >= val_start) & (df_flow["timestamp"] < val_end)]
    df_te = df_flow[df_flow["timestamp"] >= test_start]

    def build_block(sub_df: pd.DataFrame, cap: int) -> np.ndarray:
        if sub_df.empty or (sub_df["timestamp"].iloc[-1] - sub_df["timestamp"].iloc[0]) < window_seconds:
            return empty
        inst = constructor.construct_sliding_windows(sub_df, window_seconds=window_seconds, slide_step_seconds=slide_step)
        if len(inst) == 0:
            return empty
        if len(inst) > cap:
            idx = np.linspace(0, len(inst) - 1, cap, dtype=int)
            inst = inst[idx]
        return inst

    return build_block(df_tr, max_train), build_block(df_va, max_val), build_block(df_te, max_test)


def train_and_eval_inception(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    class_names: List[str],
    epochs: int = 20,
    batch_size: int = 64,
    patience: int = 5
) -> Dict[str, Any]:
    """
    Fits train-only Z-score normalization, trains InceptionTime with early stopping,
    and returns complete test Accuracy, Macro-F1, Weighted-F1, Per-Class Report, and CM.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Strict Train-Only Normalization (ZERO leakage)
    mean_tr = np.mean(X_tr, axis=(0, 2), keepdims=True)
    std_tr = np.std(X_tr, axis=(0, 2), keepdims=True)
    std_tr[std_tr == 0.0] = 1.0

    X_tr_n = ((X_tr - mean_tr) / std_tr).astype(np.float32)
    X_va_n = ((X_va - mean_tr) / std_tr).astype(np.float32)
    X_te_n = ((X_te - mean_tr) / std_tr).astype(np.float32)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va_n), torch.from_numpy(y_va)), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_n), torch.from_numpy(y_te)), batch_size=batch_size, shuffle=False)

    model = InceptionTime(
        in_channels=43,
        num_classes=len(class_names),
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32
    )
    trainer = Trainer(model, device=device, learning_rate=1e-3)
    trainer.fit(tr_loader, va_loader, epochs=epochs, patience=patience)

    _, _, _, targets, preds = trainer.evaluate(te_loader)
    acc = float(accuracy_score(targets, preds)) * 100.0
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))
    labels_idx = list(range(len(class_names)))
    report = classification_report(targets, preds, labels=labels_idx, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(targets, preds, labels=labels_idx).tolist()

    return {
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_va)),
        "test_samples": int(len(X_te)),
        "accuracy_percent": round(acc, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "class_names": class_names,
        "confusion_matrix": cm,
        "detailed_report": report
    }


def run_zenodo_chronological_benchmark() -> Dict[str, Any]:
    """
    Suite B: Zenodo (102 capture segments across Canada, England, Japan; VPN + Non-VPN).
    Uses un-normalized raw features from table3_dataset_m60.npz and splits EVERY capture
    segment chronologically with a purge gap (>=5 windows / >=60s) so ZERO packets or
    windows overlap across Train / Validation / Test, and fits Z-score stats on Train ONLY.
    """
    print("\n" + "=" * 80)
    print("BENCHMARK 1: ZENODO (ALL 3 COUNTRIES, VPN + NON-VPN) - ZERO-LEAKAGE BLOCK SPLIT")
    print("=" * 80)

    d = np.load(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz", allow_pickle=True)
    # Undo global standardization to eliminate normalization leakage
    X_raw = (d["X"] * d["std"] + d["mean"]).astype(np.float32)
    y_app = d["y_app"]
    y_vpn = d["y_vpn"]
    countries = d["countries"]

    # Identify contiguous capture segments in exact extraction order
    segments = []
    start = 0
    for i in range(1, len(y_app)):
        if y_app[i] != y_app[i - 1] or y_vpn[i] != y_vpn[i - 1] or countries[i] != countries[i - 1]:
            segments.append((start, i, str(countries[start]), str(y_vpn[start]), str(y_app[start])))
            start = i
    segments.append((start, len(y_app), str(countries[start]), str(y_vpn[start]), str(y_app[start])))

    X_tr_l, yb_tr_l, ya_tr_l = [], [], []
    X_va_l, yb_va_l, ya_va_l = [], [], []
    X_te_l, yb_te_l, ya_te_l = [], [], []
    used_segments = 0

    # Purge gap in window indices: for 150-window ~1.5hr files, step ~36s -> 4 windows ~144s > 60s
    purge_idx_gap = 5

    for s, e, cntry, vpn_lbl, app_lbl in segments:
        seg = X_raw[s:e]
        n = len(seg)
        if n < (15 + 2 * purge_idx_gap):
            continue
        tr_end = int(0.62 * n)
        va_start = tr_end + purge_idx_gap
        va_end = int(0.78 * n)
        te_start = va_end + purge_idx_gap
        if va_start >= va_end or te_start >= n:
            continue
        used_segments += 1

        # Subsample evenly within each disjoint block for CPU efficiency without overlap
        def cap_block(arr, max_k):
            if len(arr) > max_k:
                return arr[np.linspace(0, len(arr) - 1, max_k, dtype=int)]
            return arr

        tr_b = cap_block(seg[:tr_end], 35)
        va_b = cap_block(seg[va_start:va_end], 10)
        te_b = cap_block(seg[te_start:], 15)

        bin_int = 1 if vpn_lbl == "VPN" else 0
        X_tr_l.append(tr_b); yb_tr_l.extend([bin_int] * len(tr_b)); ya_tr_l.extend([app_lbl] * len(tr_b))
        X_va_l.append(va_b); yb_va_l.extend([bin_int] * len(va_b)); ya_va_l.extend([app_lbl] * len(va_b))
        X_te_l.append(te_b); yb_te_l.extend([bin_int] * len(te_b)); ya_te_l.extend([app_lbl] * len(te_b))

    X_tr = np.concatenate(X_tr_l, axis=0)
    X_va = np.concatenate(X_va_l, axis=0)
    X_te = np.concatenate(X_te_l, axis=0)
    yb_tr = np.array(yb_tr_l, dtype=np.int64)
    yb_va = np.array(yb_va_l, dtype=np.int64)
    yb_te = np.array(yb_te_l, dtype=np.int64)

    print(f"[+] Valid Chronological Segments: {used_segments} / {len(segments)} | Train={len(X_tr)}, Val={len(X_va)}, Test={len(X_te)}", flush=True)
    print("[*] Training Binary VPN Classifier (Zero-Leakage Block Split)...", flush=True)
    bin_res = train_and_eval_inception(X_tr, yb_tr, X_va, yb_va, X_te, yb_te, ["Non_VPN", "VPN"], epochs=12, batch_size=128, patience=3)
    print(f"  => Binary VPN Accuracy: {bin_res['accuracy_percent']}% | Macro-F1: {bin_res['macro_f1']} | CM: {bin_res['confusion_matrix']}", flush=True)

    # Application Classifier trained on BOTH VPN + Non-VPN combined
    app_classes = sorted(list(set(ya_tr_l) & set(ya_te_l)))
    app_map = {c: i for i, c in enumerate(app_classes)}

    def filt(X, ya):
        m = np.array([a in app_map for a in ya])
        return X[m], np.array([app_map[a] for a in np.array(ya)[m]], dtype=np.int64)

    Xa_tr, ya_tr = filt(X_tr, ya_tr_l)
    Xa_va, ya_va = filt(X_va, ya_va_l)
    Xa_te, ya_te = filt(X_te, ya_te_l)

    print(f"[*] Training {len(app_classes)}-App Classifier (VPN + Non-VPN Combined, Zero-Leakage Block Split)...", flush=True)
    app_combined_res = train_and_eval_inception(Xa_tr, ya_tr, Xa_va, ya_va, Xa_te, ya_te, app_classes, epochs=15, batch_size=128, patience=4)
    print(f"  => App (VPN+NonVPN) Accuracy: {app_combined_res['accuracy_percent']}% | Macro-F1: {app_combined_res['macro_f1']}", flush=True)

    # Also train & evaluate Cross-Country (Canada+England -> Japan) with BOTH VPN+NonVPN App Training
    X_ce_tr_l, y_ce_tr_l, X_ce_va_l, y_ce_va_l, X_jp_l, y_jp_l = [], [], [], [], [], []
    for s, e, cntry, vpn_lbl, app_lbl in segments:
        seg = X_raw[s:e]
        if cntry == "Japan":
            sub = cap_block(seg, 25)
            X_jp_l.append(sub); y_jp_l.extend([app_lbl] * len(sub))
        else:
            n = len(seg)
            split_pt = max(1, int(0.8 * n))
            tr_s = cap_block(seg[:split_pt], 35)
            va_s = cap_block(seg[min(n - 1, split_pt + 2):], 10)
            if len(tr_s) > 0:
                X_ce_tr_l.append(tr_s); y_ce_tr_l.extend([app_lbl] * len(tr_s))
            if len(va_s) > 0:
                X_ce_va_l.append(va_s); y_ce_va_l.extend([app_lbl] * len(va_s))

    Xce_tr, yce_tr = filt(np.concatenate(X_ce_tr_l, axis=0), y_ce_tr_l)
    Xce_va, yce_va = filt(np.concatenate(X_ce_va_l, axis=0), y_ce_va_l)
    Xjp_te, yjp_te = filt(np.concatenate(X_jp_l, axis=0), y_jp_l)
    print(f"[*] Training {len(app_classes)}-App Cross-Country Model (VPN+NonVPN Canada+England -> Unseen Japan)...", flush=True)
    app_cross_res = train_and_eval_inception(Xce_tr, yce_tr, Xce_va, yce_va, Xjp_te, yjp_te, app_classes, epochs=15, batch_size=128, patience=4)
    print(f"  => App Cross-Country (VPN+NonVPN -> Japan) Accuracy: {app_cross_res['accuracy_percent']}% | Macro-F1: {app_cross_res['macro_f1']}", flush=True)

    return {
        "segments_evaluated": used_segments,
        "binary_vpn": bin_res,
        "app_combined_vpn_and_nonvpn": app_combined_res,
        "app_cross_country_vpn_and_nonvpn_to_japan": app_cross_res
    }


def run_iscx_deduplicated_benchmark(constructor: Table3FeatureConstructor) -> Dict[str, Any]:
    """Suite C: ISCX Deduplicated + Zero Temporal Overlap Benchmark."""
    print("\n" + "=" * 80)
    print("BENCHMARK 2: ISCX VPN-NONVPN (DEDUPLICATED, ZERO-LEAKAGE BLOCK SPLIT)")
    print("=" * 80)

    seen_sigs = set()
    X_tr_l, yb_tr_l, ya_tr_l = [], [], []
    X_va_l, yb_va_l, ya_va_l = [], [], []
    X_te_l, yb_te_l, ya_te_l = [], [], []
    dup_skipped = 0
    short_skipped = 0

    def map_iscx_app(stem: str) -> str:
        s = stem.lower().replace("_", "").replace("-", "")
        if "aimchat" in s: return "AIM_Chat"
        if "email" in s: return "Email"
        if "facebookaudio" in s: return "Facebook_Audio"
        if "facebookvideo" in s: return "Facebook_Video"
        if "facebookchat" in s: return "Facebook_Chat"
        if "hangoutsaudio" in s: return "Hangouts_Audio"
        if "hangoutschat" in s: return "Hangouts_Chat"
        if "bittorrent" in s: return "BitTorrent"
        if "ftps" in s: return "FTPS"
        return "Other"

    for side, bin_int in [("vpn", 1), ("nonvpn", 0)]:
        files = sorted(glob.glob(str(ROOT_DIR / "data" / "iscx" / side / "tsv" / "*.tsv")))
        for f in files:
            df = pd.read_csv(f, sep="\t", usecols=["timestamp", "packet_size", "direction"])
            dur = round(float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]), 1) if len(df) > 1 else 0.0
            sig = (side, len(df), dur)
            if sig in seen_sigs:
                dup_skipped += 1
                continue
            seen_sigs.add(sig)

            x_tr, x_va, x_te = split_flow_chronological_disjoint(df, constructor, slide_step=10, max_train=45, max_val=12, max_test=15)
            if len(x_tr) == 0 or len(x_va) == 0 or len(x_te) == 0:
                short_skipped += 1
                continue
            app_lbl = map_iscx_app(Path(f).stem)
            X_tr_l.append(x_tr); yb_tr_l.extend([bin_int]*len(x_tr)); ya_tr_l.extend([app_lbl]*len(x_tr))
            X_va_l.append(x_va); yb_va_l.extend([bin_int]*len(x_va)); ya_va_l.extend([app_lbl]*len(x_va))
            X_te_l.append(x_te); yb_te_l.extend([bin_int]*len(x_te)); ya_te_l.extend([app_lbl]*len(x_te))

    X_tr = np.concatenate(X_tr_l, axis=0)
    X_va = np.concatenate(X_va_l, axis=0)
    X_te = np.concatenate(X_te_l, axis=0)
    yb_tr = np.array(yb_tr_l, dtype=np.int64)
    yb_va = np.array(yb_va_l, dtype=np.int64)
    yb_te = np.array(yb_te_l, dtype=np.int64)

    print(f"[+] Unique long ISCX files used (skipped {dup_skipped} mirror/duplicates, {short_skipped} <300s): Train={len(X_tr)}, Val={len(X_va)}, Test={len(X_te)}", flush=True)
    bin_res = train_and_eval_inception(X_tr, yb_tr, X_va, yb_va, X_te, yb_te, ["Non_VPN", "VPN"], epochs=15, batch_size=64, patience=4)
    print(f"  => ISCX Binary Accuracy (Zero-Leakage): {bin_res['accuracy_percent']}% | Macro-F1: {bin_res['macro_f1']} | CM: {bin_res['confusion_matrix']}", flush=True)

    # Application detection (filter classes present in all splits, VPN + NonVPN combined)
    common_apps = sorted(list(set(ya_tr_l) & set(ya_va_l) & set(ya_te_l)))
    app_map = {c: i for i, c in enumerate(common_apps)}

    def filt_apps(X, ya):
        mask = np.array([a in app_map for a in ya])
        return X[mask], np.array([app_map[a] for a in np.array(ya)[mask]], dtype=np.int64)

    Xa_tr, ya_tr_i = filt_apps(X_tr, ya_tr_l)
    Xa_va, ya_va_i = filt_apps(X_va, ya_va_l)
    Xa_te, ya_te_i = filt_apps(X_te, ya_te_l)

    app_res = train_and_eval_inception(Xa_tr, ya_tr_i, Xa_va, ya_va_i, Xa_te, ya_te_i, common_apps, epochs=15, batch_size=64, patience=4)
    print(f"  => ISCX App Accuracy (Zero-Leakage, {len(common_apps)} classes): {app_res['accuracy_percent']}% | Macro-F1: {app_res['macro_f1']}", flush=True)

    # Also VPN-only App Detection on ISCX without leakage
    vpn_tr_m = (yb_tr == 1)
    vpn_va_m = (yb_va == 1)
    vpn_te_m = (yb_te == 1)
    ya_tr_arr = np.array(ya_tr_l)
    ya_va_arr = np.array(ya_va_l)
    ya_te_arr = np.array(ya_te_l)
    vpn_apps = sorted(list(set(ya_tr_arr[vpn_tr_m]) & set(ya_va_arr[vpn_va_m]) & set(ya_te_arr[vpn_te_m])))
    vmap = {c: i for i, c in enumerate(vpn_apps)}

    def filt_vpn_apps(X, ya, m):
        sub_X, sub_ya = X[m], ya[m]
        keep = np.array([a in vmap for a in sub_ya])
        return sub_X[keep], np.array([vmap[a] for a in sub_ya[keep]], dtype=np.int64)

    Xva_tr, yva_tr = filt_vpn_apps(X_tr, ya_tr_arr, vpn_tr_m)
    Xva_va, yva_va = filt_vpn_apps(X_va, ya_va_arr, vpn_va_m)
    Xva_te, yva_te = filt_vpn_apps(X_te, ya_te_arr, vpn_te_m)
    app_vpn_only_res = train_and_eval_inception(Xva_tr, yva_tr, Xva_va, yva_va, Xva_te, yva_te, vpn_apps, epochs=15, batch_size=64, patience=4)
    print(f"  => ISCX App VPN-Only Accuracy (Zero-Leakage, {len(vpn_apps)} classes): {app_vpn_only_res['accuracy_percent']}% | Macro-F1: {app_vpn_only_res['macro_f1']}", flush=True)

    return {
        "duplicates_removed": dup_skipped,
        "binary_vpn": bin_res,
        "app_combined": app_res,
        "app_vpn_only": app_vpn_only_res
    }


def run_realworld_pcap_suite() -> Dict[str, Any]:
    """Suite A: Evaluates TieredClassifier across ALL verified local PCAP captures."""
    print("\n" + "=" * 80)
    print("BENCHMARK 3: REAL-WORLD TIERED PIPELINE (ALL VERIFIED LOCAL PCAP CAPTURES)")
    print("=" * 80)

    # Catalog of actual verified files with honest ground-truth labels
    # (path, gt_vpn, gt_app_in_zenodo_17_or_None)
    captures = [
        (r"C:\Users\anilh\project\entropy_calcuation_pcap\vpn_video1_pcap.pcapng", "VPN", "Youtube"),
        (r"C:\Users\anilh\project\entropy_calcuation_pcap\vpn_traffic.pcap.pcapng", "VPN", None),
        (r"C:\Users\anilh\project\entropy_calcuation_pcap\video_non_vpn.pcap", "Non_VPN", "Youtube"),
        (r"C:\Users\anilh\project\entropy_calcuation_pcap\normal_traffic.pcap.pcapng", "Non_VPN", None),
        (r"C:\Users\anilh\Downloads\OpenVPN_TCP_tls-auth.pcapng", "VPN", None),
        (r"C:\Users\anilh\Downloads\OpenVPN_UDP_tls-auth.pcapng", "VPN", None),
        (r"C:\Users\anilh\Downloads\ikev2_s2s_ipsec_vpn_aes_gcm.pcapng", "VPN", None),
        (r"C:\Users\anilh\Downloads\nat-t-ipsec-vpn.pcapng", "VPN", None),
        (r"C:\Users\anilh\Downloads\wireguard-ping-tcp.pcap", "VPN", None),
        (r"C:\Users\anilh\Downloads\youtube_eth0.pcap", "VPN", "Youtube"),
        (r"C:\Users\anilh\Downloads\vpn_youtube_A.pcap", "VPN", "Youtube"),
        (r"C:\Users\anilh\Downloads\testing_non-vpn.pcapng", "Non_VPN", None),
        (r"C:\Users\anilh\Downloads\quic-tls-handshake.pcapng", "Non_VPN", None),
        (r"C:\Users\anilh\Downloads\Gmail.pcap", "Non_VPN", None),
    ]

    clf = TieredClassifier(enable_llm=False)
    per_file = []
    y_bin_true, y_bin_pred = [], []
    y_app_true, y_app_pred = [], []

    for p_str, gt_v, gt_a in captures:
        p = Path(p_str)
        if not p.exists():
            continue
        res = clf.classify_pcap(str(p), ground_truth_vpn=gt_v, ground_truth_app=gt_a, verbose=False)
        pred_v = res["final_verdict"]
        app_eval = res["application_evaluation"]
        pred_a = res["application_detected"]
        conf_a = res["application_confidence"]
        short_w = app_eval.get("short_capture_warning")

        y_bin_true.append(1 if gt_v == "VPN" else 0)
        y_bin_pred.append(1 if pred_v == "VPN" else 0)
        if gt_a is not None:
            y_app_true.append(gt_a)
            y_app_pred.append(pred_a)

        entry = {
            "file": p.name,
            "gt_vpn": gt_v,
            "pred_vpn": pred_v,
            "execution_path": res["execution_path"],
            "tier2_vpn_prob_pct": res["tier2_heuristic_based"]["vpn_probability_pct"],
            "ml_vpn_softmax_pct": (res.get("ml_binary_evaluation") or {}).get("mean_vpn_softmax_percent"),
            "gt_app": gt_a,
            "pred_app": pred_a,
            "app_softmax_conf_pct": conf_a,
            "window_count": app_eval.get("window_count", 0),
            "short_warning": short_w
        }
        per_file.append(entry)
        print(f"  {p.name:36s} | GT={gt_v:7s} -> Pred={pred_v:7s} ({res['execution_path']:25s}) | App={pred_a:16s} (softmax={conf_a:5.1f}%, win={entry['window_count']})")

    acc_b = float(accuracy_score(y_bin_true, y_bin_pred)) * 100.0
    f1_b = float(f1_score(y_bin_true, y_bin_pred, zero_division=0))
    cm_b = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1]).tolist()

    acc_a = float(accuracy_score(y_app_true, y_app_pred)) * 100.0 if y_app_true else 0.0
    f1_a = float(f1_score(y_app_true, y_app_pred, average="macro", zero_division=0)) if y_app_true else 0.0

    print(f"\n  => Real-World Binary VPN Accuracy: {acc_b:.2f}% | F1: {f1_b:.4f} | CM (TN,FP / FN,TP): {cm_b}")
    print(f"  => Real-World App Accuracy (N={len(y_app_true)} labeled): {acc_a:.2f}% | Macro-F1: {f1_a:.4f}")

    return {
        "total_files": len(per_file),
        "binary_accuracy_percent": round(acc_b, 2),
        "binary_f1": round(f1_b, 4),
        "binary_confusion_matrix": cm_b,
        "app_labeled_count": len(y_app_true),
        "app_accuracy_percent": round(acc_a, 2),
        "app_macro_f1": round(f1_a, 4),
        "per_file_results": per_file
    }


def main():
    t0 = time.time()
    constructor = Table3FeatureConstructor()

    zenodo_res = run_zenodo_chronological_benchmark()
    iscx_res = run_iscx_deduplicated_benchmark(constructor)
    realworld_res = run_realworld_pcap_suite()

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "methodology": "Chronological Block-Disjoint (60s purge gap), File Deduplicated, Train-Only Z-score Normalization",
        "zenodo_chronological_zero_leakage": zenodo_res,
        "iscx_chronological_zero_leakage": iscx_res,
        "realworld_tiered_pcap_suite": realworld_res
    }

    out_path = ROOT_DIR / "results" / "realistic_benchmark_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[+] Saved complete realistic benchmark report to: {out_path} ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
