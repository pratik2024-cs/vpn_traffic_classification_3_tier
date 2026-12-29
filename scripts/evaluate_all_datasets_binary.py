# This is Rule based + Heularstic model checkout
"""
Unified All-Datasets Binary VPN Detection Evaluator
Location: scripts/evaluate_all_datasets_binary.py

Combines BOTH Zenodo Multi-Country (Canada, England, Japan; VPN + Non-VPN)
and UNB ISCX 2016 (deduplicated VPN + Non-VPN) into a single zero-leakage
chronological block-disjoint benchmark (purge gap + Train-only normalization).
"""

import sys
import json
import time
import glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.features.feature_constructor import Table3FeatureConstructor
from scripts.evaluate_realistic_benchmarks import (
    split_flow_chronological_disjoint,
    train_and_eval_inception,
)


def cap_block(arr: np.ndarray, max_k: int) -> np.ndarray:
    if len(arr) > max_k:
        return arr[np.linspace(0, len(arr) - 1, max_k, dtype=int)]
    return arr


def main():
    t0 = time.time()
    print("=" * 80)
    print("UNIFIED ALL-DATASET BINARY VPN DETECTION (ZENODO + ISCX)")
    print("=" * 80, flush=True)

    X_tr_l, yb_tr_l = [], []
    X_va_l, yb_va_l = [], []
    X_te_l, yb_te_l = [], []

    # 1. Load Zenodo (all 3 countries, VPN + Non-VPN)
    d = np.load(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz", allow_pickle=True)
    X_raw = (d["X"] * d["std"] + d["mean"]).astype(np.float32)
    y_app = d["y_app"]
    y_vpn = d["y_vpn"]
    countries = d["countries"]

    segments = []
    start = 0
    for i in range(1, len(y_app)):
        if y_app[i] != y_app[i - 1] or y_vpn[i] != y_vpn[i - 1] or countries[i] != countries[i - 1]:
            segments.append((start, i, str(y_vpn[start])))
            start = i
    segments.append((start, len(y_app), str(y_vpn[start])))

    purge_idx_gap = 5
    zen_segs = 0
    for s, e, vpn_lbl in segments:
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
        zen_segs += 1
        b_int = 1 if vpn_lbl == "VPN" else 0
        tr_b = cap_block(seg[:tr_end], 30)
        va_b = cap_block(seg[va_start:va_end], 8)
        te_b = cap_block(seg[te_start:], 12)
        X_tr_l.append(tr_b); yb_tr_l.extend([b_int] * len(tr_b))
        X_va_l.append(va_b); yb_va_l.extend([b_int] * len(va_b))
        X_te_l.append(te_b); yb_te_l.extend([b_int] * len(te_b))

    # 2. Load ISCX (deduplicated VPN + Non-VPN)
    constructor = Table3FeatureConstructor()
    seen_sigs = set()
    iscx_files = 0
    for side, b_int in [("vpn", 1), ("nonvpn", 0)]:
        for f in sorted(glob.glob(str(ROOT_DIR / "data" / "iscx" / side / "tsv" / "*.tsv"))):
            df = pd.read_csv(f, sep="\t", usecols=["timestamp", "packet_size", "direction"])
            dur = round(float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]), 1) if len(df) > 1 else 0.0
            sig = (side, len(df), dur)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            x_tr, x_va, x_te = split_flow_chronological_disjoint(
                df, constructor, slide_step=10, max_train=45, max_val=12, max_test=15
            )
            if len(x_tr) == 0 or len(x_va) == 0 or len(x_te) == 0:
                continue
            iscx_files += 1
            X_tr_l.append(x_tr); yb_tr_l.extend([b_int] * len(x_tr))
            X_va_l.append(x_va); yb_va_l.extend([b_int] * len(x_va))
            X_te_l.append(x_te); yb_te_l.extend([b_int] * len(x_te))

    X_tr = np.concatenate(X_tr_l, axis=0)
    X_va = np.concatenate(X_va_l, axis=0)
    X_te = np.concatenate(X_te_l, axis=0)
    yb_tr = np.array(yb_tr_l, dtype=np.int64)
    yb_va = np.array(yb_va_l, dtype=np.int64)
    yb_te = np.array(yb_te_l, dtype=np.int64)

    print(f"[+] Pooled captures: Zenodo={zen_segs} segments, ISCX={iscx_files} files", flush=True)
    print(f"[+] Split Sizes: Train={len(X_tr)} | Val={len(X_va)} | Test={len(X_te)}", flush=True)

    res = train_and_eval_inception(
        X_tr, yb_tr, X_va, yb_va, X_te, yb_te,
        ["Non_VPN", "VPN"], epochs=12, batch_size=128, patience=3
    )
    res["zenodo_segments"] = zen_segs
    res["iscx_unique_files"] = iscx_files
    res["elapsed_seconds"] = round(time.time() - t0, 1)

    out_path = ROOT_DIR / "results" / "all_datasets_binary_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n" + "=" * 80)
    print(f"UNIFIED ALL-DATASET BINARY VPN ACCURACY: {res['accuracy_percent']}%")
    print(f"MACRO-F1: {res['macro_f1']} | WEIGHTED-F1: {res['weighted_f1']}")
    print(f"CM: {res['confusion_matrix']}")
    print(f"Saved report to: {out_path}")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
