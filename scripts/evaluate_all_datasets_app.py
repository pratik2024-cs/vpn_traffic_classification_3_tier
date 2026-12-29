# This is Rule based + Heularstic model checkout
"""
Unified All-Datasets Application Detection Evaluator
Location: scripts/evaluate_all_datasets_app.py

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


def map_iscx_app(stem: str) -> str:
    s = stem.lower().replace("_", "").replace("-", "")
    if "aimchat" in s: return "ISCX_AIM_Chat"
    if "email" in s: return "ISCX_Email"
    if "facebookaudio" in s: return "ISCX_Facebook_Audio"
    if "facebookvideo" in s: return "ISCX_Facebook_Video"
    if "facebookchat" in s: return "ISCX_Facebook_Chat"
    if "hangoutsaudio" in s: return "ISCX_Hangouts_Audio"
    if "hangoutschat" in s: return "ISCX_Hangouts_Chat"
    if "bittorrent" in s: return "ISCX_BitTorrent"
    if "ftps" in s: return "ISCX_FTPS"
    return "Other"


def cap_block(arr: np.ndarray, max_k: int) -> np.ndarray:
    if len(arr) > max_k:
        return arr[np.linspace(0, len(arr) - 1, max_k, dtype=int)]
    return arr


def main():
    t0 = time.time()
    print("=" * 80)
    print("UNIFIED ALL-DATASET APPLICATION DETECTION (ZENODO + ISCX, VPN + NON-VPN)")
    print("=" * 80, flush=True)

    X_tr_l, ya_tr_l, src_tr_l = [], [], []
    X_va_l, ya_va_l, src_va_l = [], [], []
    X_te_l, ya_te_l, src_te_l = [], [], []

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
            segments.append((start, i, str(y_app[start])))
            start = i
    segments.append((start, len(y_app), str(y_app[start])))

    purge_idx_gap = 5
    zen_segs = 0
    for s, e, app_lbl in segments:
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
        tr_b = cap_block(seg[:tr_end], 30)
        va_b = cap_block(seg[va_start:va_end], 8)
        te_b = cap_block(seg[te_start:], 12)
        X_tr_l.append(tr_b); ya_tr_l.extend([app_lbl] * len(tr_b)); src_tr_l.extend(["Zenodo"] * len(tr_b))
        X_va_l.append(va_b); ya_va_l.extend([app_lbl] * len(va_b)); src_va_l.extend(["Zenodo"] * len(va_b))
        X_te_l.append(te_b); ya_te_l.extend([app_lbl] * len(te_b)); src_te_l.extend(["Zenodo"] * len(te_b))

    # 2. Load ISCX (deduplicated VPN + Non-VPN)
    constructor = Table3FeatureConstructor()
    seen_sigs = set()
    iscx_files = 0
    for side in ["vpn", "nonvpn"]:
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
            app_lbl = map_iscx_app(Path(f).stem)
            X_tr_l.append(x_tr); ya_tr_l.extend([app_lbl] * len(x_tr)); src_tr_l.extend(["ISCX"] * len(x_tr))
            X_va_l.append(x_va); ya_va_l.extend([app_lbl] * len(x_va)); src_va_l.extend(["ISCX"] * len(x_va))
            X_te_l.append(x_te); ya_te_l.extend([app_lbl] * len(x_te)); src_te_l.extend(["ISCX"] * len(x_te))

    X_tr = np.concatenate(X_tr_l, axis=0)
    X_va = np.concatenate(X_va_l, axis=0)
    X_te = np.concatenate(X_te_l, axis=0)

    common_apps = sorted(list(set(ya_tr_l) & set(ya_va_l) & set(ya_te_l)))
    app_map = {c: i for i, c in enumerate(common_apps)}

    def filt(X, ya):
        m = np.array([a in app_map for a in ya])
        return X[m], np.array([app_map[a] for a in np.array(ya)[m]], dtype=np.int64)

    Xa_tr, ya_tr = filt(X_tr, ya_tr_l)
    Xa_va, ya_va = filt(X_va, ya_va_l)
    Xa_te, ya_te = filt(X_te, ya_te_l)

    print(f"[+] Pooled captures: Zenodo={zen_segs} segments, ISCX={iscx_files} files", flush=True)
    print(f"[+] Classes ({len(common_apps)}): {common_apps}", flush=True)
    print(f"[+] Split Sizes: Train={len(Xa_tr)} | Val={len(Xa_va)} | Test={len(Xa_te)}", flush=True)

    res = train_and_eval_inception(
        Xa_tr, ya_tr, Xa_va, ya_va, Xa_te, ya_te,
        common_apps, epochs=15, batch_size=128, patience=4
    )
    res["zenodo_segments"] = zen_segs
    res["iscx_unique_files"] = iscx_files
    res["elapsed_seconds"] = round(time.time() - t0, 1)

    out_path = ROOT_DIR / "results" / "all_datasets_app_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n" + "=" * 80)
    print(f"UNIFIED ALL-DATASET APP DETECTION ACCURACY: {res['accuracy_percent']}%")
    print(f"MACRO-F1: {res['macro_f1']} | WEIGHTED-F1: {res['weighted_f1']}")
    print(f"Saved full report & confusion matrix to: {out_path}")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
