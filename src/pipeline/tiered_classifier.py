# This is Rule based + Heularstic model checkout
"""
Tiered Pipeline Orchestrator (Rules + Heuristics + InceptionTime Deep Learning)
Location: src/pipeline/tiered_classifier.py

Coordinates:
- Tier 1: Deterministic IANA/RFC Port mapping, Handshake gating, Opcode Algorithm 1, ACK behavior.
- Tier 2: Shannon Entropy calculation (bits/byte), Structural packet size concentration, JA4 TLS lookup.
- Routing:
    * Tier 1 == VPN -> Tier 1 Explainability + Metrics -> InceptionTime Application Detection
    * Tier 2 == VPN -> Tier 2 Explainability + Metrics -> InceptionTime Application Detection
    * Both == VPN   -> Dual-Tier Combined Explainability + Metrics -> InceptionTime Application Detection
    * Neither == VPN -> Fallback to InceptionTime Time-Series Model (Binary detection + App detection + 1D-CAM)
- Comprehensive Evaluation: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix at every tier!
"""

import os
import sys
import json
import socket
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
import torch
import dpkt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.rules.port_detector import PortRuleDetector
from src.rules.handshake_detector import HandshakeDetector
from src.rules.opcode_fingerprinter import OpcodeFingerprinter
from src.rules.ack_analyzer import ProtocolAckAnalyzer
from src.heuristics.entropy_profiler import EntropyProfiler
from src.heuristics.ja4_fingerprinter import JA4Fingerprinter
from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor, apply_normalization
from src.models.inception_time import InceptionTime, build_inception_model
from src.explainability.cam_explainer import InceptionTimeExplainer
from src.explainability.llm_explainer import LLMTrafficExplainer


def read_pcap_packets_dpkt(file_path: str, max_packets: int = 1000) -> List[Dict[str, Any]]:
    """
    High-speed, zero-dependency PCAP/PCAPNG packet extractor using dpkt.
    Supports Ethernet (DLT_EN10MB), Raw IP/TUN (DLT_RAW=101), and Linux SLL (DLT_LINUX_SLL=113).
    """
    packets = []
    with open(file_path, "rb") as f:
        magic = f.read(4)
        f.seek(0)
        try:
            reader = dpkt.pcapng.Reader(f) if magic == b"\n\r\r\n" else dpkt.pcap.Reader(f)
            dlt = reader.datalink() if hasattr(reader, "datalink") else dpkt.pcap.DLT_EN10MB
            for ts, buf in reader:
                try:
                    ip = None
                    if dlt == dpkt.pcap.DLT_RAW or dlt == 12:
                        ver = (buf[0] >> 4) if len(buf) > 0 else 0
                        if ver == 4:
                            ip = dpkt.ip.IP(buf)
                        elif ver == 6:
                            ip = dpkt.ip6.IP6(buf)
                    elif dlt == dpkt.pcap.DLT_LINUX_SLL:
                        sll = dpkt.sll.SLL(buf)
                        if isinstance(sll.data, (dpkt.ip.IP, dpkt.ip6.IP6)):
                            ip = sll.data
                    else:
                        eth = dpkt.ethernet.Ethernet(buf)
                        if isinstance(eth.data, (dpkt.ip.IP, dpkt.ip6.IP6)):
                            ip = eth.data

                    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                        continue
                    proto = "TCP" if isinstance(ip.data, dpkt.tcp.TCP) else ("UDP" if isinstance(ip.data, dpkt.udp.UDP) else None)
                    if not proto:
                        continue
                    l4 = ip.data
                    payload = bytes(l4.data)
                    
                    src_ip_str = socket.inet_ntoa(ip.src) if isinstance(ip, dpkt.ip.IP) else str(ip.src)
                    dst_ip_str = socket.inet_ntoa(ip.dst) if isinstance(ip, dpkt.ip.IP) else str(ip.dst)

                    packets.append({
                        "time": float(ts),
                        "src_ip": src_ip_str,
                        "dst_ip": dst_ip_str,
                        "src_port": int(l4.sport),
                        "dst_port": int(l4.dport),
                        "proto": proto,
                        "packet_len": len(buf),
                        "payload": payload,
                        "tcp_flags": getattr(l4, "flags", 0)
                    })
                    if len(packets) >= max_packets:
                        break
                except Exception:
                    continue
        except Exception as e:
            print(f"[!] Warning reading packets with dpkt: {e}")
    return packets


def compute_binary_metrics_and_cm(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    """
    Calculates Accuracy, Precision, Recall, F1-Score, and 2x2 Confusion Matrix.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "confusion_matrix": {"TN": 0, "FP": 0, "FN": 0, "TP": 0},
            "matrix_ascii": "No instances to evaluate"
        }

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    prec = float(precision_score(y_true, y_pred, zero_division=0)) * 100.0
    rec = float(recall_score(y_true, y_pred, zero_division=0)) * 100.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    ascii_matrix = (
        f"               Predicted Non-VPN   Predicted VPN\n"
        f"Actual Non-VPN       TN: {tn:<6d}       FP: {fp:<6d}\n"
        f"Actual VPN           FN: {fn:<6d}       TP: {tp:<6d}"
    )

    return {
        "accuracy": round(acc, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "matrix_ascii": ascii_matrix
    }


def compute_multiclass_metrics_and_cm(
    y_true: List[str],
    y_pred: List[str],
    all_classes: List[str]
) -> Dict[str, Any]:
    """
    Calculates Multi-Class Accuracy, Macro F1, Weighted F1, and Confusion Matrix.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            "accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0,
            "confusion_matrix": {},
            "matrix_ascii": "No instances to evaluate"
        }

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    active_classes = sorted(list(set(y_true + y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=active_classes)

    cm_dict = {}
    for i, true_cls in enumerate(active_classes):
        cm_dict[true_cls] = {}
        for j, pred_cls in enumerate(active_classes):
            cm_dict[true_cls][pred_cls] = int(cm[i, j])

    # Build ASCII confusion table for active classes
    header = f"{'Actual Class':<18} | " + " | ".join([f"{c[:10]:<10}" for c in active_classes])
    sep = "-" * len(header)
    rows = [header, sep]
    for i, true_cls in enumerate(active_classes):
        counts_str = " | ".join([f"{cm[i, j]:<10d}" for j in range(len(active_classes))])
        rows.append(f"{true_cls[:18]:<18} | {counts_str}")
    ascii_matrix = "\n".join(rows)

    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "active_classes": active_classes,
        "confusion_matrix": cm_dict,
        "matrix_ascii": ascii_matrix
    }


class TieredClassifier:
    """
    Unified Hierarchical Traffic Classifier executing Rule-based,
    Heuristic-based, and InceptionTime deep-learning methods.

    Enhanced with:
    - Ensemble inference (probability averaging)
    - Softmax margin thresholding for OOD detection
    - Train-only normalization (no test data leakage)
    """

    def __init__(self, signatures_dir: Optional[str] = None, model_suite: str = "zenodo", enable_llm: bool = True):
        self.model_suite = model_suite
        self.enable_llm = enable_llm
        self.port_detector = PortRuleDetector()
        self.handshake_detector = HandshakeDetector(inspection_window=15)
        self.opcode_fingerprinter = OpcodeFingerprinter(observation_window=100)
        self.ack_analyzer = ProtocolAckAnalyzer(sample_size=200)
        self.entropy_profiler = EntropyProfiler(sample_limit=500)
        self.ja4_fingerprinter = JA4Fingerprinter(signatures_dir=signatures_dir)
        self.flow_extractor = FlowFilterExtractor()
        self.feature_constructor = Table3FeatureConstructor()
        self.llm_explainer = LLMTrafficExplainer(lazy_load=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # OOD Detection threshold (softmax margin)
        self.ood_margin_threshold = 0.15  # If max_softmax - 2nd_max < 0.15, flag as Low Confidence

        # Load ensemble models for application detection
        self._load_ensemble_models()

    def _load_ensemble_models(self):
        """Load ensemble checkpoints for probability averaging."""
        self.app_ensemble = None
        self.bin_model = None
        self.bin_ensemble = None

        if self.model_suite.lower() == "zenodo":
            app_ensemble_path = ROOT_DIR / "results" / "app_enhanced" / "app_model_ensemble.pt"
            bin_ensemble_path = ROOT_DIR / "results" / "app_enhanced" / "inceptiontime_binary_vpn_model.pt"
        else:
            app_ensemble_path = ROOT_DIR / "results" / "iscx" / "app_detection" / "app_ensemble.pt"
            bin_ensemble_path = ROOT_DIR / "results" / "iscx" / "binary" / "bin_ensemble.pt"

        if app_ensemble_path.exists():
            try:
                self.app_ensemble = torch.load(app_ensemble_path, map_location=self.device, weights_only=False)
                print(f"[+] Loaded application ensemble from {app_ensemble_path}")
            except Exception as e:
                print(f"[!] Failed to load app ensemble: {e}")

        if bin_ensemble_path.exists():
            try:
                ckpt_obj = torch.load(bin_ensemble_path, map_location=self.device, weights_only=False)
                if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
                    cfg = ckpt_obj.get("config", {})
                    self.bin_model = build_inception_model(
                        in_channels=43,
                        num_classes=2,
                        num_blocks=cfg.get("num_blocks", 2),
                        depth_per_block=cfg.get("depth_per_block", 3),
                        nb_filters=cfg.get("nb_filters", 32),
                        use_attention=cfg.get("use_attention", False),
                    )
                    self.bin_model.load_state_dict(ckpt_obj["state_dict"])
                    self.bin_ensemble = ckpt_obj
                else:
                    self.bin_model = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
                    self.bin_model.load_state_dict(ckpt_obj)
                self.bin_model.to(self.device)
                self.bin_model.eval()
                print(f"[+] Loaded binary VPN model from {bin_ensemble_path}")
            except Exception as e:
                print(f"[!] Failed to load binary model: {e}")

    def _ensemble_predict_app(self, instances_norm: np.ndarray, app_classes: List[str]) -> Optional[Dict[str, Any]]:
        """
        Run ensemble inference with softmax probability averaging and OOD margin check.
        Expects `instances_norm` to already be normalized consistently with ensemble stats.
        """
        if self.app_ensemble is None:
            return None

        x_tensor = torch.from_numpy(instances_norm).to(self.device)
        ensemble_classes = list(self.app_ensemble.get("classes", app_classes))
        cfg = self.app_ensemble.get("config", {})
        model_paths = self.app_ensemble.get("models", [])
        model_dir = ROOT_DIR / "results" / ("app_enhanced" if self.model_suite.lower() == "zenodo" else "iscx/app_detection")

        all_probs = []
        for model_path in model_paths:
            full_path = model_dir / model_path
            if not full_path.exists():
                continue

            model = build_inception_model(
                in_channels=43,
                num_classes=len(ensemble_classes),
                num_blocks=cfg.get("num_blocks", 3),
                depth_per_block=cfg.get("depth_per_block", 3),
                nb_filters=cfg.get("nb_filters", 32),
                dropout=0.2,
                use_attention=cfg.get("use_attention", False),
            )
            model.load_state_dict(torch.load(full_path, map_location=self.device, weights_only=True))
            model.to(self.device)
            model.eval()

            with torch.no_grad():
                logits = model(x_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)

        if not all_probs:
            return None

        ensemble_probs = np.mean(all_probs, axis=0)  # (N_windows, N_classes)
        mean_probs = np.mean(ensemble_probs, axis=0)  # (N_classes,)
        preds = np.argmax(ensemble_probs, axis=1)

        pred_labels = [ensemble_classes[p] for p in preds]
        app_pred_counts = pd.Series(pred_labels).value_counts()
        dominant_app = str(app_pred_counts.index[0])
        window_agreement_pct = (app_pred_counts.iloc[0] / len(preds)) * 100.0

        dom_idx = ensemble_classes.index(dominant_app)
        softmax_conf_pct = float(mean_probs[dom_idx]) * 100.0

        # OOD Detection via top-2 softmax margin
        sorted_probs = np.sort(mean_probs)[::-1]
        margin = float(sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0))
        is_ood = bool(margin < self.ood_margin_threshold)

        top3_idx = np.argsort(mean_probs)[::-1][:3]
        top3_candidates = [
            {"application": ensemble_classes[int(i)], "softmax_percent": round(float(mean_probs[int(i)]) * 100.0, 2)}
            for i in top3_idx
        ]

        return {
            "dominant_application": dominant_app,
            "confidence_percent": round(float(softmax_conf_pct), 2),
            "confidence_status": "Low Confidence (Ambiguous Margin)" if is_ood else "High Confidence",
            "window_agreement_percent": round(float(window_agreement_pct), 2),
            "window_count": len(preds),
            "top3_candidates": top3_candidates,
            "window_distribution": {str(k): int(v) for k, v in app_pred_counts.items()},
            "ood_detected": is_ood,
            "softmax_margin": round(margin, 4),
            "_ensemble_probs": ensemble_probs,
            "_ensemble_classes": ensemble_classes,
        }

    def _ensemble_predict_binary(self, instances_norm: np.ndarray) -> Dict[str, Any]:
        """Run binary VPN ensemble inference"""
        if not hasattr(self, 'bin_model') or self.bin_model is None:
            return None

        x_tensor = torch.from_numpy(instances_norm).to(self.device)

        with torch.no_grad():
            logits = self.bin_model(x_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

        vpn_count = int(np.sum(preds == 1))
        vpn_pct = (vpn_count / len(preds)) * 100.0
        mean_vpn_softmax = float(np.mean(probs[:, 1])) * 100.0
        ml_verdict = "VPN" if mean_vpn_softmax >= 50.0 else "NON_VPN"

        return {
            "verdict": ml_verdict,
            "vpn_percent": round(vpn_pct, 2),
            "non_vpn_percent": round(100.0 - vpn_pct, 2),
            "mean_vpn_softmax_percent": round(mean_vpn_softmax, 2),
            "total_windows": len(preds)
        }

    def _extract_primary_metadata(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extracts 5-tuple and basic flow counters from loaded packets."""
        if packets:
            p0 = packets[0]
            return {
                "src_ip": p0["src_ip"],
                "dst_ip": p0["dst_ip"],
                "src_port": p0["src_port"],
                "dst_port": p0["dst_port"],
                "proto": p0["proto"],
                "total_packets": len(packets)
            }
        return {
            "src_ip": "Unknown", "dst_ip": "Unknown",
            "src_port": 0, "dst_port": 0,
            "proto": "RAW", "total_packets": 0
        }

    def _infer_ground_truth_from_name(self, filename: str) -> Tuple[Optional[str], Optional[str]]:
        """Infers ground truth VPN status and application from filename conventions."""
        fn = filename.lower()
        
        # VPN status
        if "_non_vpn" in fn or "nonvpn" in fn or "non_vpn" in fn:
            gt_vpn = "Non_VPN"
        elif "_vpn" in fn or "vpn_" in fn or "-vpn" in fn:
            gt_vpn = "VPN"
        else:
            gt_vpn = None

        # Known applications
        known_apps = [
            "Youtube", "Netflix", "Vimeo", "GoogleMeets", "Zoom", "Microsoft_teams",
            "Skype_video", "Skype_chat", "Skype_files", "Facebook", "GoogleHangouts",
            "Telegram_chat", "Telegram_files", "Whatsapp_chat", "Whatsapp_files",
            "Dropbox", "Gdrive"
        ]
        gt_app = None
        for app in known_apps:
            clean_app = app.lower().replace("_", "")
            clean_fn = fn.replace("_", "").replace("-", "")
            if clean_app in clean_fn:
                gt_app = app
                break

        return gt_vpn, gt_app

    def _run_ml_application_detection(
        self,
        pcap_path: str,
        out_path: Path,
        model_suite: str,
        ground_truth_app: Optional[str] = None,
        target_port: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Runs the trained InceptionTime Application Classifier to identify
        the application running (either inside a VPN tunnel or in native traffic).

        Enhanced with ensemble inference and OOD detection.
        """
        if model_suite.lower() == "iscx":
            app_stats_path = ROOT_DIR / "results" / "iscx" / "app_detection" / "app_normalization.npz"
            app_stats_data = np.load(app_stats_path, allow_pickle=True)
            mean_app = app_stats_data["mean"]
            std_app = app_stats_data["std"]
            app_classes = list(app_stats_data["classes"])
            app_model_ckpt = ROOT_DIR / "results" / "iscx" / "app_detection" / "iscx_app_model.pt"
        else:
            stats_path = ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"
            stats_data = np.load(stats_path, allow_pickle=True)
            mean_app = stats_data["mean"]
            std_app = stats_data["std"]
            app_classes = sorted(list(set(stats_data["y_app"])))
            app_model_ckpt = ROOT_DIR / "results" / "inceptiontime_app_model.pt"

        # Extract largest flow TSV (or prioritize targeted VPN port if detected)
        tsv_path = out_path / f"{Path(pcap_path).stem}_flow.tsv"
        re_extract = True
        if tsv_path.exists():
            try:
                df_flow = pd.read_csv(tsv_path, sep="\t")
                if target_port is not None and not df_flow.empty:
                    tp_str = str(target_port)
                    if str(df_flow.iloc[0].get("src_port", "")) == tp_str or str(df_flow.iloc[0].get("dst_port", "")) == tp_str:
                        re_extract = False
                elif target_port is None and not df_flow.empty:
                    re_extract = False
            except Exception:
                re_extract = True

        if re_extract:
            df_flow = self.flow_extractor.extract_largest_flow_tshark(
                str(pcap_path),
                output_tsv_path=str(tsv_path),
                target_port=target_port
            )

        if df_flow.empty:
            return {
                "dominant_application": "Unclassified (Flow Extraction Failed)",
                "confidence_percent": 0.0,
                "window_count": 0,
                "cam_plot_path": None,
                "top_features": [],
                "metrics": None
            }

        duration_seconds = float(df_flow["timestamp"].iloc[-1] - df_flow["timestamp"].iloc[0]) if len(df_flow) > 1 else 0.0
        short_capture_warning = None
        if duration_seconds < 60.0:
            short_capture_warning = (
                f"Capture flow duration ({duration_seconds:.1f}s) < 60s InceptionTime window; "
                f"remaining {max(0.0, 60.0 - duration_seconds):.1f}s zero-padded."
            )

        # Use speed-invariant features and/or RevIN if ensemble was trained with them
        cfg = self.app_ensemble.get("config", {}) if self.app_ensemble is not None else {}
        use_speed_invariant = bool(cfg.get("speed_invariant", False))
        apply_revin = bool(cfg.get("apply_revin", False))

        app_constructor = (
            Table3FeatureConstructor(speed_invariant=use_speed_invariant)
            if use_speed_invariant != self.feature_constructor.speed_invariant
            else self.feature_constructor
        )
        instances = app_constructor.construct_sliding_windows(
            df_flow, window_seconds=60, slide_step_seconds=1,
            apply_revin=apply_revin
        )

        if len(instances) == 0:
            return {
                "dominant_application": "Unclassified (Flow Duration < 60s)",
                "confidence_percent": 0.0,
                "window_agreement_percent": 0.0,
                "window_count": 0,
                "flow_duration_seconds": round(duration_seconds, 2),
                "short_capture_warning": short_capture_warning,
                "top3_candidates": [],
                "cam_plot_path": None,
                "top_features": [],
                "metrics": None
            }

        # Try ensemble inference first
        if self.app_ensemble is not None:
            ensemble_mean = self.app_ensemble.get("mean")
            ensemble_std = self.app_ensemble.get("std")
            ensemble_classes = list(self.app_ensemble.get("classes", app_classes))
            if ensemble_mean is not None and ensemble_std is not None:
                instances_norm = apply_normalization(instances, ensemble_mean, ensemble_std)
            else:
                instances_norm = apply_normalization(instances, mean_app, std_app)

            ensemble_result = self._ensemble_predict_app(instances_norm, ensemble_classes)
            if ensemble_result is not None:
                ensemble_probs = ensemble_result.pop("_ensemble_probs", None)
                active_classes = ensemble_result.pop("_ensemble_classes", ensemble_classes)

                metrics_dict = None
                if ground_truth_app and ensemble_probs is not None:
                    preds = np.argmax(ensemble_probs, axis=1)
                    pred_labels = [active_classes[p] for p in preds]
                    y_true = [ground_truth_app] * len(pred_labels)
                    metrics_dict = compute_multiclass_metrics_and_cm(y_true, pred_labels, active_classes)
                    metrics_dict["ground_truth"] = ground_truth_app

                # Generate 1D-CAM Explainability (use first ensemble model)
                cam_plot_path = out_path / f"app_explanation_{Path(pcap_path).stem}.png"
                model_dir = ROOT_DIR / "results" / ("app_enhanced" if self.model_suite.lower() == "zenodo" else "iscx/app_detection")
                first_model_path = model_dir / self.app_ensemble["models"][0]
                if first_model_path.exists():
                    cam_model = build_inception_model(
                        in_channels=43,
                        num_classes=len(active_classes),
                        num_blocks=cfg.get("num_blocks", 3),
                        depth_per_block=cfg.get("depth_per_block", 3),
                        nb_filters=cfg.get("nb_filters", 32),
                        dropout=0.2,
                        use_attention=cfg.get("use_attention", False),
                    )
                    cam_model.load_state_dict(torch.load(first_model_path, map_location=self.device, weights_only=True))
                    cam_model.to(self.device)
                    cam_model.eval()

                    app_explainer = InceptionTimeExplainer(cam_model, active_classes, device=self.device)
                    median_idx = len(instances_norm) // 2
                    exp_app = app_explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]))
                    app_explainer.plot_explanation(exp_app, str(cam_plot_path))

                    top_feats = [
                        {"feature": feat["feature"], "importance_percent": round(float(feat["importance_percent"]), 2)}
                        for feat in exp_app.get("top_features", [])[:5]
                    ]
                else:
                    top_feats = []

                ensemble_result.update({
                    "flow_duration_seconds": round(duration_seconds, 2),
                    "short_capture_warning": short_capture_warning,
                    "cam_plot_path": str(cam_plot_path) if first_model_path.exists() else None,
                    "top_features": top_feats,
                    "metrics": metrics_dict,
                })
                return ensemble_result

        # Fallback to single model inference
        instances_norm = (instances - mean_app) / std_app
        x_tensor = torch.from_numpy(instances_norm).to(self.device)

        app_model = InceptionTime(in_channels=43, num_classes=len(app_classes), num_blocks=2, depth_per_block=3, nb_filters=32)
        app_model.load_state_dict(torch.load(app_model_ckpt, map_location=self.device))
        app_model.to(self.device)
        app_model.eval()

        with torch.no_grad():
            logits_app = app_model(x_tensor)
            probs_app = torch.softmax(logits_app, dim=1).cpu().numpy()
            preds_app = np.argmax(probs_app, axis=1)

        pred_labels = [app_classes[p] for p in preds_app]
        app_pred_counts = pd.Series(pred_labels).value_counts()
        dominant_app = app_pred_counts.index[0]
        window_agreement_pct = (app_pred_counts.iloc[0] / len(preds_app)) * 100.0

        # Calibrated softmax probability for the winning class (never default to 100% from 1 window vote)
        mean_probs = np.mean(probs_app, axis=0)
        dom_idx = app_classes.index(dominant_app)
        softmax_conf_pct = float(mean_probs[dom_idx]) * 100.0

        top3_idx = np.argsort(mean_probs)[::-1][:3]
        top3_candidates = [
            {"application": app_classes[int(i)], "softmax_percent": round(float(mean_probs[int(i)]) * 100.0, 2)}
            for i in top3_idx
        ]

        # Calculate metrics if ground truth is supplied
        metrics_dict = None
        if ground_truth_app:
            y_true = [ground_truth_app] * len(pred_labels)
            metrics_dict = compute_multiclass_metrics_and_cm(y_true, pred_labels, app_classes)
            metrics_dict["ground_truth"] = ground_truth_app

        # Generate 1D-CAM Explainability
        cam_plot_path = out_path / f"app_explanation_{Path(pcap_path).stem}.png"
        app_explainer = InceptionTimeExplainer(app_model, app_classes, device=self.device)
        median_idx = len(instances_norm) // 2
        exp_app = app_explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]))
        app_explainer.plot_explanation(exp_app, str(cam_plot_path))

        top_feats = []
        for feat in exp_app.get("top_features", [])[:5]:
            top_feats.append({
                "feature": feat["feature"],
                "importance_percent": round(float(feat["importance_percent"]), 2)
            })

        return {
            "dominant_application": dominant_app,
            "confidence_percent": round(float(softmax_conf_pct), 2),
            "window_agreement_percent": round(float(window_agreement_pct), 2),
            "window_count": len(preds_app),
            "flow_duration_seconds": round(duration_seconds, 2),
            "short_capture_warning": short_capture_warning,
            "top3_candidates": top3_candidates,
            "cam_plot_path": str(cam_plot_path),
            "top_features": top_feats,
            "window_distribution": {k: int(v) for k, v in app_pred_counts.items()},
            "metrics": metrics_dict
        }

    def _run_ml_binary_vpn_detection(
        self,
        pcap_path: str,
        out_path: Path,
        model_suite: str,
        ground_truth_vpn: Optional[str] = None,
        target_port: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Runs the trained InceptionTime Binary Classifier (VPN vs Non-VPN)
        using 43 Table III time-series features over 60s windows.

        Enhanced with ensemble inference.
        """
        if model_suite.lower() == "iscx":
            stats_path = ROOT_DIR / "results" / "iscx" / "binary" / "binary_normalization.npz"
            bin_model_ckpt = ROOT_DIR / "results" / "iscx" / "binary" / "iscx_binary_vpn_model.pt"
        else:
            stats_path = ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"
            bin_model_ckpt = ROOT_DIR / "results" / "inceptiontime_binary_vpn_model.pt"

        stats_data = np.load(stats_path, allow_pickle=True)
        mean_vals = stats_data["mean"]
        std_vals = stats_data["std"]

        tsv_path = out_path / f"{Path(pcap_path).stem}_flow.tsv"
        re_extract = True
        if tsv_path.exists():
            try:
                df_flow = pd.read_csv(tsv_path, sep="\t")
                if target_port is not None and not df_flow.empty:
                    tp_str = str(target_port)
                    if str(df_flow.iloc[0].get("src_port", "")) == tp_str or str(df_flow.iloc[0].get("dst_port", "")) == tp_str:
                        re_extract = False
                elif target_port is None and not df_flow.empty:
                    re_extract = False
            except Exception:
                re_extract = True

        if re_extract:
            df_flow = self.flow_extractor.extract_largest_flow_tshark(
                str(pcap_path),
                output_tsv_path=str(tsv_path),
                target_port=target_port
            )

        if df_flow.empty:
            return {
                "verdict": "NON_VPN",
                "vpn_percent": 0.0,
                "non_vpn_percent": 100.0,
                "mean_vpn_softmax_percent": 0.0,
                "total_windows": 0,
                "cam_plot_path": None,
                "top_features": [],
                "metrics": None
            }

        duration_seconds = float(df_flow["timestamp"].iloc[-1] - df_flow["timestamp"].iloc[0]) if len(df_flow) > 1 else 0.0
        bin_cfg = self.bin_ensemble.get("config", {}) if self.bin_ensemble is not None else {}
        if bin_cfg.get("speed_invariant", False):
            bin_constructor = Table3FeatureConstructor(speed_invariant=True)
            instances = bin_constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=1)
        else:
            instances = self.feature_constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=1)

        if len(instances) == 0:
            return {
                "verdict": "NON_VPN",
                "vpn_percent": 0.0,
                "non_vpn_percent": 100.0,
                "mean_vpn_softmax_percent": 0.0,
                "flow_duration_seconds": round(duration_seconds, 2),
                "total_windows": 0,
                "cam_plot_path": None,
                "top_features": [],
                "metrics": None
            }

        if self.bin_ensemble is not None and "mean" in self.bin_ensemble and "std" in self.bin_ensemble:
            instances_norm = apply_normalization(instances, self.bin_ensemble["mean"], self.bin_ensemble["std"])
        else:
            instances_norm = apply_normalization(instances, mean_vals, std_vals)

        # Try ensemble inference first
        if hasattr(self, 'bin_model') and self.bin_model is not None:
            ensemble_result = self._ensemble_predict_binary(instances_norm)
            if ensemble_result is not None:
                # Calculate metrics if ground truth is supplied
                metrics_dict = None
                if ground_truth_vpn:
                    gt_int = 1 if "vpn" in ground_truth_vpn.lower() and "non" not in ground_truth_vpn.lower() else 0
                    y_true = [gt_int] * ensemble_result["total_windows"]
                    preds = [1 if ensemble_result["verdict"] == "VPN" else 0] * ensemble_result["total_windows"]
                    metrics_dict = compute_binary_metrics_and_cm(y_true, preds)
                    metrics_dict["ground_truth"] = "VPN" if gt_int == 1 else "Non_VPN"

                # 1D-CAM Explainability on Binary VPN
                cam_plot_path = out_path / f"vpn_binary_explanation_{Path(pcap_path).stem}.png"
                bin_classes = ["Non_VPN", "VPN"]
                bin_explainer = InceptionTimeExplainer(self.bin_model, bin_classes, device=self.device)
                median_idx = len(instances_norm) // 2
                exp_vpn = bin_explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]), target_class=1 if ensemble_result["verdict"]=="VPN" else 0)
                bin_explainer.plot_explanation(exp_vpn, str(cam_plot_path))

                top_feats = []
                for feat in exp_vpn.get("top_features", [])[:5]:
                    top_feats.append({
                        "feature": feat["feature"],
                        "importance_percent": round(float(feat["importance_percent"]), 2)
                    })

                ensemble_result.update({
                    "flow_duration_seconds": round(duration_seconds, 2),
                    "cam_plot_path": str(cam_plot_path),
                    "top_features": top_feats,
                    "metrics": metrics_dict
                })
                return ensemble_result

        # Fallback to single model
        x_tensor = torch.from_numpy(instances_norm).to(self.device)

        bin_classes = ["Non_VPN", "VPN"]
        bin_model = InceptionTime(in_channels=43, num_classes=2, num_blocks=2, depth_per_block=3, nb_filters=32)
        bin_model.load_state_dict(torch.load(bin_model_ckpt, map_location=self.device))
        bin_model.to(self.device)
        bin_model.eval()

        with torch.no_grad():
            logits_bin = bin_model(x_tensor)
            probs_bin = torch.softmax(logits_bin, dim=1).cpu().numpy()
            preds_bin = np.argmax(probs_bin, axis=1)

        vpn_count = int(np.sum(preds_bin == 1))
        vpn_pct = (vpn_count / len(preds_bin)) * 100.0
        mean_vpn_softmax = float(np.mean(probs_bin[:, 1])) * 100.0
        ml_verdict = "VPN" if mean_vpn_softmax >= 50.0 else "NON_VPN"

        # Calculate metrics if ground truth is supplied
        metrics_dict = None
        if ground_truth_vpn:
            gt_int = 1 if "vpn" in ground_truth_vpn.lower() and "non" not in ground_truth_vpn.lower() else 0
            y_true = [gt_int] * len(preds_bin)
            metrics_dict = compute_binary_metrics_and_cm(y_true, list(preds_bin))
            metrics_dict["ground_truth"] = "VPN" if gt_int == 1 else "Non_VPN"

        # 1D-CAM Explainability on Binary VPN
        cam_plot_path = out_path / f"vpn_binary_explanation_{Path(pcap_path).stem}.png"
        bin_explainer = InceptionTimeExplainer(bin_model, bin_classes, device=self.device)
        median_idx = len(instances_norm) // 2
        exp_vpn = bin_explainer.explain_instance(torch.from_numpy(instances_norm[median_idx]), target_class=1 if ml_verdict=="VPN" else 0)
        bin_explainer.plot_explanation(exp_vpn, str(cam_plot_path))

        top_feats = []
        for feat in exp_vpn.get("top_features", [])[:5]:
            top_feats.append({
                "feature": feat["feature"],
                "importance_percent": round(float(feat["importance_percent"]), 2)
            })

        return {
            "verdict": ml_verdict,
            "vpn_percent": round(vpn_pct, 2),
            "non_vpn_percent": round(100.0 - vpn_pct, 2),
            "mean_vpn_softmax_percent": round(mean_vpn_softmax, 2),
            "flow_duration_seconds": round(duration_seconds, 2),
            "total_windows": len(preds_bin),
            "cam_plot_path": str(cam_plot_path),
            "top_features": top_feats,
            "metrics": metrics_dict
        }

    def classify_pcap(
        self,
        pcap_path: str,
        output_dir: Optional[str] = None,
        model_suite: Optional[str] = None,
        ground_truth_vpn: Optional[str] = None,
        ground_truth_app: Optional[str] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Executes the entire Tiered Classification flow on a PCAP file:
        Tier 1 (Rules) + Tier 2 (Heuristics) -> Path Routing -> InceptionTime ML.
        Computes Accuracy, Precision, Recall, F1, and Confusion Matrix at every tier!
        """
        pcap_file = Path(pcap_path)
        if not pcap_file.exists():
            raise FileNotFoundError(f"Target PCAP file does not exist: {pcap_path}")

        suite = model_suite or self.model_suite
        out_path = Path(output_dir) if output_dir else ROOT_DIR / "results" / "tiered_eval"
        out_path.mkdir(parents=True, exist_ok=True)

        if verbose:
            print("\n" + "=" * 80)
            print(f"[*] STARTING END-TO-END TIERED TRAFFIC CLASSIFICATION")
            print(f"[*] Target Capture: {pcap_file.name} ({pcap_file.stat().st_size / (1024*1024):.2f} MB)")
            print("=" * 80)

        # Auto-infer ground truth if not explicitly provided
        inferred_vpn, inferred_app = self._infer_ground_truth_from_name(pcap_file.name)
        gt_vpn = ground_truth_vpn if (ground_truth_vpn and ground_truth_vpn.lower() != "auto") else inferred_vpn
        gt_app = ground_truth_app if (ground_truth_app and ground_truth_app.lower() != "auto") else inferred_app

        # Stage 0: High-Speed Packet Extraction with dpkt (up to 1000 packets)
        if verbose:
            print(f"\n[STEP 1/6] Ingesting PCAP and isolating primary flow endpoints...")
        packets = read_pcap_packets_dpkt(str(pcap_file), max_packets=1000)
        flow_meta = self._extract_primary_metadata(packets)
        sport, dport, proto = flow_meta["src_port"], flow_meta["dst_port"], flow_meta["proto"]

        if verbose:
            print(f"  -> Extracted Flow: {flow_meta['src_ip']}:{sport} <-> {flow_meta['dst_ip']}:{dport} ({proto})")
            print(f"  -> Inspected {flow_meta['total_packets']} lead transport packets.")
            if gt_vpn or gt_app:
                print(f"  -> Ground Truth Reference: VPN={gt_vpn or 'Unknown'}, Application={gt_app or 'Unknown'}")

        # -------------------------------------------------------------
        # TIER 1: RULE-BASED DETECTION (Deterministic Protocol Rules)
        # -------------------------------------------------------------
        if verbose:
            print(f"\n[STEP 2/6] Tier 1: Checking Default VPN Ports & Opcode Fingerprints...")
        port_eval = self.port_detector.evaluate_ports(sport, dport, proto)
        handshake_eval = self.handshake_detector.inspect_packets(packets)
        is_initial_conn = handshake_eval["is_initial_connection"]
        opcode_eval = self.opcode_fingerprinter.analyze_stream(packets, is_initial_connection=is_initial_conn)
        ack_eval = self.ack_analyzer.analyze_openvpn_ack_behavior(packets)
        mtu_eval = self.ack_analyzer.analyze_mtu_clamping(packets)

        # Deterministic Rule Proof (100% accuracy) requires BOTH:
        #   1. Exclusive default VPN port match (identifies which VPN type), AND
        #   2. Matching protocol-specific Handshake / Opcode verification for that VPN type.
        t1_matched = False
        t1_service = None
        t1_confidence = "NONE"
        t1_reasons = []

        port_is_excl = bool(port_eval.get("matched") and port_eval.get("is_exclusive", False))
        port_svc = str(port_eval.get("service") or "")
        hs_type = handshake_eval.get("handshake_type")
        op_matched = bool(opcode_eval.get("matched"))
        op_svc = str(opcode_eval.get("service") or "")

        if port_is_excl:
            t1_service = port_svc
            handshake_verified_for_port = False
            if "OpenVPN" in port_svc and (hs_type == "OPENVPN_RESET" or (op_matched and op_svc == "OpenVPN")):
                handshake_verified_for_port = True
            elif "WireGuard" in port_svc and (hs_type in ("WIREGUARD_INIT", "WIREGUARD_RESP") or (op_matched and op_svc == "WireGuard")):
                handshake_verified_for_port = True
            elif "PPTP" in port_svc and (op_matched and op_svc == "PPTP"):
                handshake_verified_for_port = True
            elif ("IPsec" in port_svc or "L2TP" in port_svc) and hs_type == "IPSEC_IKE":
                handshake_verified_for_port = True

            if handshake_verified_for_port:
                t1_matched = True
                t1_confidence = "100% (Default Port + Protocol Handshake Match)"
                t1_reasons.append(
                    f"100% Deterministic Proof: {port_eval['explanation']} Verified matching {port_svc} handshake/opcode ({hs_type or opcode_eval.get('reason')})."
                )
            else:
                t1_reasons.append(
                    f"Partial Signal Only: Default port matched {port_svc}, but matching {port_svc} handshake/opcode was NOT found (mid-session or unverified). Cannot claim 100% accuracy; routing to Tier 2 probabilistic heuristics & InceptionTime Binary ML."
                )

        t1_verdict = "VPN" if t1_matched else "INCONCLUSIVE"

        if verbose:
            print(f"  -> Port Check: Port {port_eval['matched_port']}/{proto} ({port_eval['service']}) -> {port_eval['verdict']} (Exclusive: {port_eval.get('is_exclusive', False)})")
            print(f"  -> Opcode Analysis: {opcode_eval['reason']}")
            print(f"  => Tier 1 Rule-Based Verdict: {t1_verdict} (Confidence: {t1_confidence})")

        # Tier 1 Metrics calculation against Ground Truth
        tier1_metrics = None
        if gt_vpn:
            gt_int = 1 if "vpn" in gt_vpn.lower() and "non" not in gt_vpn.lower() else 0
            pred_int = 1 if t1_verdict == "VPN" else 0
            tier1_metrics = compute_binary_metrics_and_cm([gt_int], [pred_int])
            tier1_metrics["ground_truth"] = "VPN" if gt_int == 1 else "Non_VPN"

        tier1_summary = {
            "verdict": t1_verdict,
            "detected_service": t1_service,
            "confidence": t1_confidence,
            "port_evaluation": port_eval,
            "handshake_evaluation": handshake_eval,
            "opcode_evaluation": opcode_eval,
            "ack_evaluation": ack_eval,
            "mtu_evaluation": mtu_eval,
            "metrics": tier1_metrics,
            "reasons": t1_reasons
        }

        # -------------------------------------------------------------
        # TIER 2: PROBABILISTIC HEURISTICS & BEHAVIORAL PROFILING
        # (Handshake Gating, ACK Analyzer, Entropy, Structural, JA4)
        # -------------------------------------------------------------
        if verbose:
            print(f"\n[STEP 3/6] Tier 2: Evaluating Probabilistic Heuristics (Handshake, ACK, Entropy, JA4)...")
        entropy_eval = self.entropy_profiler.profile_packets(packets)
        ja4_eval = self.ja4_fingerprinter.analyze_stream(packets)

        # Retrieve continuous probabilities from all behavioral indicators
        p_handshake = handshake_eval.get("vpn_probability", 0.50)
        p_ack = ack_eval.get("vpn_probability", 0.50)
        p_mtu = mtu_eval.get("vpn_probability", 0.50)
        p_entropy = entropy_eval.get("vpn_probability", 0.50)
        p_ja4 = ja4_eval.get("vpn_probability", 0.50)

        # Dynamic weight normalization based on available active indicators
        weights = {
            "entropy": 0.35,
            "mtu": 0.20,
            "ja4": 0.20 if ja4_eval.get("matched") else 0.05,
            "ack": 0.15 if ack_eval.get("ack_count", 0) > 0 else 0.05,
            "handshake": 0.20 if handshake_eval.get("is_initial_connection") else 0.05
        }
        total_w = sum(weights.values())
        aggregate_prob = round((
            weights["entropy"] * p_entropy +
            weights["mtu"] * p_mtu +
            weights["ja4"] * p_ja4 +
            weights["ack"] * p_ack +
            weights["handshake"] * p_handshake
        ) / total_w, 3)
        aggregate_prob_pct = round(aggregate_prob * 100.0, 1)

        t2_likelihood_status = (
            "Highly Likely VPN" if aggregate_prob >= 0.85 else (
                "Likely VPN" if aggregate_prob >= 0.65 else (
                    "Likely NON-VPN" if aggregate_prob >= 0.35 else "Highly Likely NON-VPN"
                )
            )
        )
        t2_verdict = "VPN" if aggregate_prob >= 0.65 else ("NON_VPN" if aggregate_prob <= 0.35 else "INCONCLUSIVE")

        t2_reasons = [
            f"Shannon Entropy H = {entropy_eval['avg_payload_entropy']} bits/byte (Prob: {entropy_eval.get('vpn_probability_pct', 50.0):.1f}%).",
            f"Packet Size Dominance: Top-1 size {entropy_eval.get('top1_dominant_size', 0)}B represents {entropy_eval.get('top1_dominance_pct', 0.0)}% of traffic.",
            f"Handshake Indicator: {handshake_eval['details']} (Prob: {p_handshake*100:.0f}%).",
            f"ACK Analyzer: {ack_eval['reason']} (Prob: {p_ack*100:.0f}%).",
            f"MTU Clamping: {mtu_eval['reason']} (Prob: {p_mtu*100:.0f}%).",
            f"JA4 Fingerprint: {ja4_eval['reason']} (Prob: {p_ja4*100:.0f}%)."
        ]

        if verbose:
            print(f"  -> Handshake Gating: Captured={is_initial_conn} ({handshake_eval['handshake_type'] or 'Mid-Session'}, Prob: {p_handshake*100:.0f}%) [Non-guarantee]")
            print(f"  -> ACK & MTU Clamping: ACK Prob: {p_ack*100:.0f}%, MTU Prob: {p_mtu*100:.0f}% [Non-guarantee]")
            print(f"  -> Shannon Entropy: H = {entropy_eval['avg_payload_entropy']} bits/byte (Prob: {entropy_eval.get('vpn_probability_pct', 50.0):.1f}%)")
            print(f"  -> Structural Concentration: Top-1 size {entropy_eval.get('top1_dominant_size', 0)}B ({entropy_eval.get('top1_dominance_pct', 0.0)}% dominance)")
            print(f"  -> JA4 TLS Registry: {ja4_eval.get('application_label') or 'No match'} (Prob: {p_ja4*100:.0f}%)")
            print(f"  => Aggregate Tier 2 Heuristic Probability: {aggregate_prob_pct}% ({t2_likelihood_status}) [Non-guarantee indicator]")

        # Tier 2 Metrics calculation against Ground Truth
        tier2_metrics = None
        if gt_vpn:
            gt_int = 1 if "vpn" in gt_vpn.lower() and "non" not in gt_vpn.lower() else 0
            pred_int = 1 if t2_verdict == "VPN" else 0
            tier2_metrics = compute_binary_metrics_and_cm([gt_int], [pred_int])
            tier2_metrics["ground_truth"] = "VPN" if gt_int == 1 else "Non_VPN"

        tier2_summary = {
            "verdict": t2_verdict,
            "vpn_probability": aggregate_prob,
            "vpn_probability_pct": aggregate_prob_pct,
            "likelihood_status": t2_likelihood_status,
            "guarantee_status": "PROBABILISTIC_INDICATOR (Heuristics do not guarantee VPN/Non-VPN; provides continuous probability score)",
            "handshake_evaluation": handshake_eval,
            "ack_evaluation": ack_eval,
            "mtu_evaluation": mtu_eval,
            "entropy_evaluation": entropy_eval,
            "ja4_evaluation": ja4_eval,
            "individual_probabilities": {
                "handshake_prob": p_handshake,
                "ack_prob": p_ack,
                "mtu_prob": p_mtu,
                "entropy_prob": p_entropy,
                "ja4_prob": p_ja4
            },
            "metrics": tier2_metrics,
            "reasons": t2_reasons
        }

        # -------------------------------------------------------------
        # DECISION ROUTING & EXPLAINABILITY
        # (Rules are definitive; Heuristics are probabilistic non-guarantees.
        #  If no deterministic rule exists, NEVER jump to conclusion: route to InceptionTime!)
        # -------------------------------------------------------------
        final_verdict = "UNKNOWN"
        execution_path = "UNKNOWN"
        explainability_narrative = []
        ml_binary_result = None

        tier1_is_vpn = (t1_verdict == "VPN")
        tier2_high_prob = (aggregate_prob >= 0.70)

        # Determine if a specific VPN tunnel port was detected
        detected_vpn_port = None
        if port_eval.get("matched") and port_eval.get("is_exclusive"):
            detected_vpn_port = port_eval.get("matched_port")
        elif sport in {1194, 51820, 1723, 500, 4500}:
            detected_vpn_port = sport
        elif dport in {1194, 51820, 1723, 500, 4500}:
            detected_vpn_port = dport

        if verbose:
            print(f"\n[STEP 4/6] Decision Routing & Explainability Synthesis...")

        # CASE 1: Deterministic Protocol Proof (BOTH Default Port AND Matching VPN Handshake Verified -> 100%)
        if tier1_is_vpn:
            final_verdict = "VPN"
            execution_path = "DUAL_TIER_VPN" if tier2_high_prob else "TIER1_RULE_VPN"
            explainability_narrative.append(
                f"[{execution_path} — 100% DETERMINISTIC PROOF] Default VPN port AND matching {t1_service} handshake/opcode both matched."
            )
            explainability_narrative.append(f"• Tier 1 Proof (100% certainty): {'; '.join(t1_reasons)}")
            explainability_narrative.append(
                f"• Tier 2 Probabilistic Context (Non-Deterministic): Entropy H={entropy_eval['avg_payload_entropy']} bits/byte "
                f"({entropy_eval.get('likelihood_status', 'Probabilistic Guess')}); Aggregate Heuristic Probability = {aggregate_prob_pct}% ({t2_likelihood_status})."
            )
            if verbose:
                print(f"  -> Path: {execution_path} (100% Deterministic: {t1_service} Port + Handshake Match)")
                print(f"  -> Action: Binary VPN proven 100% by protocol rules (no ML Binary features used). Routing to InceptionTime Application Detection...")

            # Binary detection is proven deterministically at 100%; do not emit ML binary raw features
            ml_binary_result = None
            app_result = self._run_ml_application_detection(str(pcap_file), out_path, suite, ground_truth_app=gt_app, target_port=detected_vpn_port)

        # CASE 2: No Deterministic Rule Match -> DO NOT JUMP TO CONCLUSION!
        # Handshake Gating, ACK Analyzer, and Heuristics only provide probabilities.
        # Must evaluate via InceptionTime Deep Learning Time-Series Model (43 Table III features)!
        else:
            execution_path = "ML_TIME_SERIES_EVALUATION"
            if port_is_excl:
                t1_gap_note = (
                    f"Port {port_eval.get('matched_port')}/{proto} matched {port_svc}, "
                    f"but lacked a matching {port_svc} handshake/opcode for 100% Tier 1 proof"
                )
            else:
                t1_gap_note = f"Port {dport}/{proto} is shared/unmapped"
            explainability_narrative.append(
                f"[ML TIME-SERIES EVALUATION] No deterministic Tier 1 rule proof ({t1_gap_note})."
            )
            explainability_narrative.append(
                f"• Tier 2 Probabilistic Heuristics: Yielded {aggregate_prob_pct}% VPN likelihood ({t2_likelihood_status}). As heuristics do not guarantee traffic status, traffic is evaluated via InceptionTime Deep Learning."
            )
            explainability_narrative.append(
                f"• Next Action: InceptionTime deep-learning model evaluating 43 Table III time-series features over 60s windows."
            )
            if verbose:
                print(f"  -> Path: ML_TIME_SERIES_EVALUATION (No deterministic rule; Heuristics provide {aggregate_prob_pct}% probability)")
                print(f"  -> Action: Refraining from premature conclusion. Running InceptionTime Binary Detection (43 Table III features)...")

            ml_binary_result = self._run_ml_binary_vpn_detection(str(pcap_file), out_path, suite, ground_truth_vpn=gt_vpn, target_port=detected_vpn_port)
            final_verdict = ml_binary_result["verdict"]

            explainability_narrative.append(
                f"• InceptionTime Binary Decision: {final_verdict} "
                f"(Softmax P(VPN)={ml_binary_result.get('mean_vpn_softmax_percent', ml_binary_result.get('vpn_percent', 0.0))}%, "
                f"{ml_binary_result.get('vpn_percent', 0.0)}% VPN windows, "
                f"{ml_binary_result.get('non_vpn_percent', 100.0)}% Non-VPN windows)."
            )

            if verbose:
                print(f"  -> ML Binary Result: {final_verdict} (VPN windows: {ml_binary_result['vpn_percent']}%)")
                print(f"  -> Running InceptionTime Application Detection...")

            app_result = self._run_ml_application_detection(str(pcap_file), out_path, suite, ground_truth_app=gt_app, target_port=detected_vpn_port)

        if verbose:
            print(f"\n[STEP 5/6] InceptionTime Deep Learning Inference Completed:")
            print(f"  -> Final Verdict: {final_verdict}")
            print(f"  -> Dominant Application: {app_result.get('dominant_application', 'Unknown')} ({app_result.get('confidence_percent', 0.0)}% confidence)")
            print(f"  -> 1D-CAM Explainability Heatmap: {app_result.get('cam_plot_path')}")
            print(f"\n[STEP 6/6] Compiling Performance Metrics & Exporting Reports...")

        # Final Overall Metrics
        overall_metrics = None
        if gt_vpn:
            gt_int = 1 if "vpn" in gt_vpn.lower() and "non" not in gt_vpn.lower() else 0
            final_int = 1 if final_verdict == "VPN" else 0
            overall_metrics = compute_binary_metrics_and_cm([gt_int], [final_int])
            overall_metrics["ground_truth"] = "VPN" if gt_int == 1 else "Non_VPN"

        # Stage 6: Generate LLM Natural Language Technical Assessment
        llm_narrative = None
        preliminary_verdict = {
            "pcap_file": pcap_file.name,
            "pcap_path": str(pcap_file),
            "flow_metadata": flow_meta,
            "ground_truth_vpn": gt_vpn,
            "ground_truth_app": gt_app,
            "execution_path": execution_path,
            "final_verdict": final_verdict,
            "overall_metrics": overall_metrics,
            "application_detected": app_result.get("dominant_application", "Unknown"),
            "application_confidence": app_result.get("confidence_percent", 0.0),
            "tier1_rule_based": tier1_summary,
            "tier2_heuristic_based": tier2_summary,
            "ml_binary_evaluation": ml_binary_result,
            "application_evaluation": app_result,
            "explainability_narrative": explainability_narrative
        }

        if self.enable_llm:
            if verbose:
                print(f"\n[STEP 6/6] Generating Natural Language Technical Report via Local LLM...")
            llm_narrative = self.llm_explainer.generate_explanation(preliminary_verdict)
            if verbose:
                print(f"  -> Generated {len(llm_narrative)} characters of natural language assessment.")

        preliminary_verdict["llm_explanation"] = llm_narrative
        return preliminary_verdict
