"""
Explainable AI (XAI) Class Activation Mapping (1D-CAM) Module
Location: src/explainability/cam_explainer.py

Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Methodological Purpose:
Provides transparent, interpretable explanations for why InceptionTime classified a given
network flow into a specific application or category:
1. 1D Class Activation Mapping (CAM): Identifies the exact temporal seconds (1 to 60)
   that triggered the classification decision.
2. Feature Saliency Attribution: Identifies which of the 43 Table III features
   (Time Delta, Packet Size, Accumulated Size, or Frame Length) had the highest influence.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional


class InceptionTimeExplainer:
    """
    Computes 1D Class Activation Maps (CAM) and feature attributions for InceptionTime models.
    """

    def __init__(self, model: nn.Module, class_names: List[str], device: torch.device):
        self.model = model.to(device)
        self.model.eval()
        self.class_names = class_names
        self.device = device
        
        # Feature names corresponding to Table III
        self.feature_names = [
            # Series 1: Time Delta
            "mu_dt_all", "std_dt_all", "mu_dt_out", "std_dt_out", "mu_dt_in", "std_dt_in",
            "mag_dt", "radius_dt", "cov_dt", "corr_dt",
            # Series 2: Packet Sizes
            "mu_sz_all", "std_sz_all", "mu_sz_out", "std_sz_out",
            "fw_250_pkts", "fw_500_pkts", "fw_750_pkts", "fw_1000_pkts", "fw_1250_pkts", "fw_1500_pkts",
            "mu_sz_in", "std_sz_in",
            "bw_250_pkts", "bw_500_pkts", "bw_750_pkts", "bw_1000_pkts", "bw_1250_pkts", "bw_1500_pkts",
            "mag_sz", "radius_sz", "cov_sz", "corr_sz",
            # Series 3: Accumulated Packet Sizes
            "mu_cum_all", "std_cum_all", "mu_cum_out", "std_cum_out",
            "mu_cum_in", "std_cum_in",
            "mag_cum", "radius_cum", "cov_cum", "corr_cum",
            # Series 4: Additional
            "total_frame_len"
        ]

    def explain_instance(
        self,
        x_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generates 1D-CAM temporal attention weights and feature importance for a single instance.
        
        Args:
            x_tensor: Input tensor of shape (1, 43, 60) or (43, 60).
            target_class: Optional target class index to explain. If None, uses argmax prediction.
            
        Returns:
            Dict containing predicted class, confidence, temporal CAM curve, and top feature attributions.
        """
        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(0)
            
        x_tensor = x_tensor.to(self.device).requires_grad_(True)
        
        # Hook activations from the last Inception block
        activations = []
        def hook_fn(module, input, output):
            activations.append(output)
            
        hook_handle = self.model.blocks[-1].register_forward_hook(hook_fn)

        # Forward pass
        logits = self.model(x_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        
        pred_idx = int(torch.argmax(probs).item()) if target_class is None else target_class
        pred_label = self.class_names[pred_idx]
        confidence = float(probs[pred_idx].item())

        # Extract weights from final classification layer
        # fc shape: (num_classes, in_features)
        fc_weights = self.model.fc.weight[pred_idx].detach().cpu().numpy()
        
        # Backward pass for feature attribution gradients
        self.model.zero_grad()
        logits[0, pred_idx].backward()
        
        # Input gradients for feature attribution
        input_grads = x_tensor.grad.squeeze(0).abs().detach().cpu().numpy()  # Shape: (43, 60)
        feature_importance = np.mean(input_grads, axis=1)                    # Shape: (43,)
        total_imp = np.sum(feature_importance) + 1e-9
        norm_importance = (feature_importance / total_imp) * 100.0           # Percentage
        
        hook_handle.remove()

        # Compute 1D-CAM over time
        # activations[0] shape: (1, Channels, Time=60)
        act = activations[0].squeeze(0).detach().cpu().numpy()  # Shape: (Channels, 60)
        cam = np.zeros(act.shape[1], dtype=np.float32)
        for k in range(len(fc_weights)):
            cam += fc_weights[k] * act[k, :]
            
        # ReLU on CAM and min-max normalization
        cam = np.maximum(cam, 0)
        cam_norm = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)

        # Top 5 most influential features
        top_indices = np.argsort(norm_importance)[::-1][:5]
        top_features = [
            {"feature": self.feature_names[i], "importance_percent": float(norm_importance[i])}
            for i in top_indices
        ]

        return {
            "predicted_class": pred_label,
            "confidence": confidence,
            "temporal_cam": cam_norm.tolist(),
            "top_features": top_features
        }

    def plot_explanation(
        self,
        explanation: Dict[str, Any],
        output_image_path: str
    ):
        """
        Saves a publication-quality explainability plot illustrating the 1D-CAM
        temporal attention and top contributing features.
        """
        out_file = Path(output_image_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        cam_curve = np.array(explanation["temporal_cam"])
        top_feats = explanation["top_features"]
        pred_name = explanation["predicted_class"]
        conf = explanation["confidence"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [1.2, 1]})

        # Subplot 1: Temporal CAM Heatmap
        time_seconds = np.arange(1, len(cam_curve) + 1)
        ax1.plot(time_seconds, cam_curve, color="#d9534f", linewidth=2.5, label="1D-CAM Activation")
        ax1.fill_between(time_seconds, 0, cam_curve, color="#d9534f", alpha=0.25)
        ax1.set_title(f"InceptionTime Temporal Explainability: '{pred_name}' (Confidence: {conf*100:.1f}%)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Time in Sliding Window (Seconds: 1 to 60)", fontsize=10)
        ax1.set_ylabel("CAM Importance", fontsize=10)
        ax1.set_xlim(1, len(cam_curve))
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right")

        # Subplot 2: Top Feature Attributions
        names = [f["feature"] for f in top_feats][::-1]
        pcts = [f["importance_percent"] for f in top_feats][::-1]
        colors = ["#2b5c8f"] * len(names)
        ax2.barh(names, pcts, color=colors, height=0.5)
        ax2.set_title("Top 5 Contributing Table III Features", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Relative Importance (%)", fontsize=10)
        ax2.grid(True, axis="x", linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(out_file, dpi=200)
        plt.close()
        print(f"[+] Saved explainability visualization to: {out_file}")
