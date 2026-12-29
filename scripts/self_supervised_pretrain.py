# This is Rule based + Heularstic model checkout
"""
Self-Supervised Pre-training for VPN Traffic Classification
Location: scripts/self_supervised_pretrain.py

Uses contrastive learning (SimCLR-style) on ALL traffic (VPN + Non-VPN)
EXCLUDING the Japan test set, to learn robust representations, then fine-tunes on application identification.

This addresses the domain shift and limited samples problem by:
1. Pre-training on Canada+England samples only (no Japan leakage)
2. Learning invariant features across domains
3. Fine-tuning on the downstream VPN app classification task
"""

import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.inception_time import InceptionTime, build_inception_model
from src.features.feature_constructor import (
    unnormalize_table3_tensor,
    transform_raw_table3_tensor,
    compute_global_normalization_stats,
    apply_normalization,
)


class ProjectionHead(nn.Module):
    """Projection head for contrastive learning (SimCLR-style)"""
    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.fc2(x)
        return x


class SSLModel(nn.Module):
    """InceptionTime backbone + Projection Head for SSL"""
    def __init__(self, backbone, projection_dim=128):
        super().__init__()
        self.backbone = backbone
        # Get backbone output dimension (after GAP, before final FC)
        self.projection = ProjectionHead(
            input_dim=self._get_backbone_out_dim(),
            hidden_dim=256,
            output_dim=projection_dim
        )

    def _get_backbone_out_dim(self):
        # InceptionTime with default params: nb_filters=32, 3 kernel sizes + 1 pool = 128 channels after last block
        with torch.no_grad():
            dummy = torch.randn(1, 43, 60)
            out = self.backbone(dummy)
            return out.shape[1]

    def forward(self, x, return_features=False):
        # Extract features before final FC
        features = self._forward_features(x)
        proj = self.projection(features)
        if return_features:
            return proj, features
        return proj

    def _forward_features(self, x):
        """Forward through backbone up to GAP (before final FC)"""
        for block in self.backbone.blocks:
            x = block(x)
        x = self.backbone.gap(x)
        x = torch.flatten(x, 1)
        return x


class ContrastiveLoss(nn.Module):
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss"""
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        """
        z_i, z_j: (batch_size, projection_dim) - embeddings of two augmented views
        """
        batch_size = z_i.shape[0]
        device = z_i.device

        # Normalize embeddings
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        # Concatenate for similarity matrix
        representations = torch.cat([z_i, z_j], dim=0)  # (2B, D)
        similarity_matrix = F.cosine_similarity(
            representations.unsqueeze(1), representations.unsqueeze(0), dim=2
        )  # (2B, 2B)

        # Create labels: positive pairs are (i, i+B) and (i+B, i)
        labels = torch.arange(batch_size, device=device)
        labels = torch.cat([labels + batch_size, labels], dim=0)  # (2B,)

        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)

        # Positive similarities
        positives = torch.cat([
            torch.diag(similarity_matrix, batch_size),
            torch.diag(similarity_matrix, -batch_size)
        ], dim=0)  # (2B,)

        # Loss
        logits = similarity_matrix / self.temperature
        loss = F.cross_entropy(logits, labels)
        return loss


class AugmentationPipeline:
    """Data augmentations for time-series contrastive learning"""
    def __init__(self, noise_std=0.01, time_warp_sigma=0.2, drop_prob=0.1):
        self.noise_std = noise_std
        self.time_warp_sigma = time_warp_sigma
        self.drop_prob = drop_prob

    def jitter(self, x):
        """Add Gaussian noise"""
        if self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            return x + noise
        return x

    def time_warp(self, x):
        """
        Vectorized 1D linear time-scale warping across (B, C, T) tensors.
        """
        if self.time_warp_sigma <= 0:
            return x
        B, C, T = x.shape
        # Smooth cumulative monotone warp per sample in batch
        steps = torch.clamp(1.0 + torch.randn(B, 1, T - 1, device=x.device) * self.time_warp_sigma, 0.5, 2.0)
        cum = torch.cat([torch.zeros(B, 1, 1, device=x.device), torch.cumsum(steps, dim=2)], dim=2)
        new_idx = cum / torch.clamp(cum[:, :, -1:], min=1e-6) * float(T - 1)

        idx0 = torch.floor(new_idx).long().clamp(0, T - 1)
        idx1 = (idx0 + 1).clamp(0, T - 1)
        weight = (new_idx - idx0.to(x.dtype)).expand(B, C, T)

        v0 = torch.gather(x, 2, idx0.expand(B, C, T))
        v1 = torch.gather(x, 2, idx1.expand(B, C, T))
        return (1.0 - weight) * v0 + weight * v1

    def channel_dropout(self, x):
        """Randomly zero out channels"""
        if self.drop_prob > 0:
            mask = (torch.rand(x.shape[1], device=x.device) > self.drop_prob).float()
            return x * mask.view(1, -1, 1)
        return x

    def __call__(self, x):
        # x: (B, C, T)
        view1 = self.channel_dropout(self.time_warp(self.jitter(x)))
        view2 = self.channel_dropout(self.time_warp(self.jitter(x)))
        return view1, view2


class SSLTrainer:
    def __init__(self, model, device, lr=3e-4, weight_decay=1e-4, temperature=0.5):
        self.model = model.to(device)
        self.device = device
        self.criterion = ContrastiveLoss(temperature=temperature)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.use_amp = (device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        self.augmentation = AugmentationPipeline(noise_std=0.01, time_warp_sigma=0.2, drop_prob=0.1)

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0

        for x_batch, _ in dataloader:
            x_batch = x_batch.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # Create two augmented views
            view1, view2 = self.augmentation(x_batch)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                z1 = self.model(view1)
                z2 = self.model(view2)
                loss = self.criterion(z1, z2)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * len(x_batch)

        return total_loss / len(dataloader.dataset)

    def fit(self, train_loader, val_loader, epochs=50, patience=10):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        best_val_loss = float('inf')
        best_weights = None
        patience_counter = 0
        history = {"train_loss": [], "val_loss": []}

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            t_loss = self.train_epoch(train_loader)

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x_batch, _ in val_loader:
                    x_batch = x_batch.to(self.device)
                    view1, view2 = self.augmentation(x_batch)
                    z1 = self.model(view1)
                    z2 = self.model(view2)
                    val_loss += self.criterion(z1, z2).item() * len(x_batch)
            val_loss /= len(val_loader.dataset)

            scheduler.step()

            history["train_loss"].append(t_loss)
            history["val_loss"].append(val_loss)

            print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {t_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        print(f"SSL Pre-training completed in {time.time() - start_time:.1f}s (Best Val Loss: {best_val_loss:.4f})")
        if best_weights:
            self.model.load_state_dict(best_weights)
        return history


def fine_tune_classifier(backbone, train_loader, val_loader, test_loader, num_classes, device, epochs=30):
    """Fine-tune the pre-trained backbone for classification"""
    # Freeze backbone initially
    for param in backbone.parameters():
        param.requires_grad = False

    # Replace final FC layer
    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)

    # Unfreeze last block + FC for fine-tuning
    for param in backbone.blocks[-1].parameters():
        param.requires_grad = True
    for param in backbone.fc.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, backbone.parameters()),
        lr=1e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1
    best_weights = None
    patience = 7
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        backbone.train()
        train_loss = 0
        all_preds, all_targets = [], []

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = backbone(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y_batch)
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(all_targets, all_preds)
        train_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        # Validation
        backbone.eval()
        val_loss = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = backbone(x_batch)
                val_loss += criterion(logits, y_batch).item() * len(y_batch)
                all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(all_targets, all_preds)
        val_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        scheduler.step()

        print(f"FT Epoch [{epoch:02d}/{epochs:02d}] Train: Loss={train_loss:.4f} Acc={train_acc*100:.2f}% F1={train_f1:.4f} | Val: Loss={val_loss:.4f} Acc={val_acc*100:.2f}% F1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = {k: v.cpu().clone() for k, v in backbone.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights:
        backbone.load_state_dict(best_weights)

    # Final test evaluation
    backbone.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            logits = backbone(x_batch)
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

    test_acc = accuracy_score(all_targets, all_preds)
    test_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return backbone, test_acc, test_f1


def main():
    parser = argparse.ArgumentParser(description="Self-Supervised Pre-training + Fine-tuning")
    parser.add_argument("--data-path", type=str, default=str(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results" / "ssl_pretrain"))
    parser.add_argument("--ssl-epochs", type=int, default=50)
    parser.add_argument("--ft-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)  # Larger for SSL
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--use-attention", action="store_true")
    parser.add_argument("--speed-invariant", action="store_true")
    parser.add_argument("--include-nonvpn", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("SELF-SUPERVISED PRE-TRAINING FOR VPN TRAFFIC CLASSIFICATION")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Device: {device}")

    # Load FULL dataset and un-normalize back to raw Table III features first (Zero Leakage!)
    print(f"\n[*] Loading dataset from {args.data_path}...")
    data = np.load(args.data_path, allow_pickle=True)
    X_raw = unnormalize_table3_tensor(data["X"], data["mean"], data["std"])
    if args.speed_invariant:
        X_raw = transform_raw_table3_tensor(X_raw, speed_invariant=True)
    y_app = data["y_app"]
    y_vpn = data["y_vpn"]
    countries = data["countries"]

    print(f"[+] Full un-normalized dataset: {X_raw.shape[0]} samples")
    print(f"[+] VPN: {(y_vpn == 'VPN').sum()} | Non-VPN: {(y_vpn == 'Non_VPN').sum()}")
    print(f"[+] Countries: Canada={(countries=='Canada').sum()}, England={(countries=='England').sum()}, Japan={(countries=='Japan').sum()}")

    # CRITICAL FIX: Exclude Japan test set from SSL pre-training and normalization stats
    non_japan_mask = (countries != "Japan")
    X_ssl_all = X_raw[non_japan_mask]
    print(f"[+] SSL Data (Canada+England only): {X_ssl_all.shape[0]} samples")

    # Split SSL data into train/val, compute stats ONLY on SSL train split
    ssl_train_idx, ssl_val_idx = train_test_split(
        np.arange(len(X_ssl_all)), test_size=0.1, random_state=42
    )

    mean_vals, std_vals = compute_global_normalization_stats(X_ssl_all[ssl_train_idx])
    X_ssl_train = apply_normalization(X_ssl_all[ssl_train_idx], mean_vals, std_vals)
    X_ssl_val = apply_normalization(X_ssl_all[ssl_val_idx], mean_vals, std_vals)

    pin_mem = (device.type == "cuda")
    ssl_train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_ssl_train), torch.zeros(len(X_ssl_train))),
        batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin_mem
    )
    ssl_val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_ssl_val), torch.zeros(len(X_ssl_val))),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
    )

    # Build backbone
    backbone = build_inception_model(
        in_channels=43,
        num_classes=128,
        num_blocks=args.num_blocks,
        depth_per_block=3,
        nb_filters=32,
        use_attention=args.use_attention,
    )

    # SSL Model
    ssl_model = SSLModel(backbone, projection_dim=args.projection_dim)

    print("\n" + "=" * 80)
    print("PHASE 1: SELF-SUPERVISED CONTRASTIVE PRE-TRAINING (Canada+England Only)")
    print("=" * 80)

    ssl_trainer = SSLTrainer(ssl_model, device, lr=3e-4, temperature=args.temperature)
    ssl_trainer.fit(ssl_train_loader, ssl_val_loader, epochs=args.ssl_epochs, patience=8)

    # Save SSL model
    torch.save(ssl_model.state_dict(), out_dir / "ssl_pretrained.pt")
    torch.save(backbone.state_dict(), out_dir / "backbone_pretrained.pt")
    print(f"[+] SSL model saved to {out_dir / 'ssl_pretrained.pt'}")

    # -------------------------------------------------------
    # PHASE 2: FINE-TUNING ON APPLICATION CLASSIFICATION
    # -------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 2: FINE-TUNING ON APPLICATION IDENTIFICATION")
    print("=" * 80)

    if args.include_nonvpn:
        vpn_mask = np.ones(len(y_vpn), dtype=bool)
    else:
        vpn_mask = (y_vpn == "VPN")

    X_ft = apply_normalization(X_raw[vpn_mask], mean_vals, std_vals)
    y_ft_apps = y_app[vpn_mask]
    ft_countries = countries[vpn_mask]

    unique_apps = sorted([str(c) for c in set(y_ft_apps)])
    app_to_id = {name: i for i, name in enumerate(unique_apps)}
    y_ft_ids = np.array([app_to_id[str(name)] for name in y_ft_apps], dtype=np.int64)

    # Capture-disjoint split
    train_val_mask = (ft_countries != "Japan")
    test_mask = (ft_countries == "Japan")

    X_train_val = X_ft[train_val_mask]
    y_train_val = y_ft_ids[train_val_mask]
    X_test = X_ft[test_mask]
    y_test = y_ft_ids[test_mask]

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val
    )

    print(f"[+] Fine-tune data: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=64, shuffle=False)

    # Fine-tune
    ft_model, test_acc, test_f1 = fine_tune_classifier(
        backbone, train_loader, val_loader, test_loader,
        num_classes=len(unique_apps), device=device, epochs=args.ft_epochs
    )

    print(f"\n[+] Fine-tuning Results:")
    print(f"    Test Accuracy:  {test_acc*100:.2f}%")
    print(f"    Test Macro F1:  {test_f1:.4f}")

    # Save fine-tuned model
    torch.save(ft_model.state_dict(), out_dir / "app_model_ssl_finetuned.pt")

    # Compare with baseline
    results = {
        "ssl_pretraining": True,
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "num_classes": len(unique_apps),
        "classes": unique_apps,
        "config": vars(args)
    }
    with open(out_dir / "ssl_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[+] Results saved to {out_dir}")


if __name__ == "__main__":
    main()