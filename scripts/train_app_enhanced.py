# This is Rule based + Heularstic model checkout
"""
Enhanced Application Identification Training Pipeline
Location: scripts/train_app_enhanced.py

Improvements over baseline:
1. Ensemble of N models with different seeds (probability averaging, NOT weight averaging)
2. Mixup data augmentation
3. Focal Loss for class imbalance
4. Label smoothing
5. Vectorized Test-time augmentation (TTA) with time-scale warping
6. VPN + Non-VPN combined training (doubles diversity)
7. Zero-leakage un-normalized extraction + speed-invariant features + optional RevIN
8. Configurable deeper architecture (3 blocks) + SE Attention via build_inception_model
"""

import sys
import os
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.inception_time import build_inception_model
from src.features.feature_constructor import (
    unnormalize_table3_tensor,
    transform_raw_table3_tensor,
    compute_global_normalization_stats,
    apply_normalization,
)


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        # inputs: (B, C), targets: (B,)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if self.alpha.type() != inputs.data.type():
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets)
            focal_loss = at * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation: interpolate between samples"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def time_warp_augment(x: torch.Tensor, sigma: float = 0.2) -> torch.Tensor:
    """
    Vectorized 1D linear time-scale warping across (B, C, T) tensors.
    """
    if sigma <= 0:
        return x
    B, C, T = x.shape
    warp_factors = torch.clamp(1.0 + torch.randn(B, 1, 1, device=x.device) * sigma, 0.5, 2.0)
    t_grid = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T)
    new_idx = torch.clamp(t_grid * warp_factors, 0.0, float(T - 1))

    idx0 = torch.floor(new_idx).long().clamp(0, T - 1)
    idx1 = (idx0 + 1).clamp(0, T - 1)
    weight = (new_idx - idx0.to(x.dtype)).expand(B, C, T)

    v0 = torch.gather(x, 2, idx0.expand(B, C, T))
    v1 = torch.gather(x, 2, idx1.expand(B, C, T))
    return (1.0 - weight) * v0 + weight * v1


def gaussian_noise_augment(x, std=0.01):
    """Add Gaussian noise to input"""
    return x + torch.randn_like(x) * std


def channel_dropout_augment(x, p=0.1):
    """Randomly zero out channels"""
    B, C, T = x.shape
    mask = (torch.rand(B, C, 1, device=x.device) > p).float()
    return x * mask


class AugmentationPipeline:
    """Test-time augmentation pipeline"""
    def __init__(self, noise_std=0.01, warp_sigma=0.2, dropout_p=0.1, n_augment=5):
        self.noise_std = noise_std
        self.warp_sigma = warp_sigma
        self.dropout_p = dropout_p
        self.n_augment = n_augment

    def __call__(self, x):
        """Generate n_augment augmented views of x"""
        # x: (B, C, T)
        augmented = [x]  # Original
        for _ in range(self.n_augment - 1):
            aug = gaussian_noise_augment(x, self.noise_std)
            aug = time_warp_augment(aug, self.warp_sigma)
            aug = channel_dropout_augment(aug, self.dropout_p)
            augmented.append(aug)
        return torch.stack(augmented, dim=1)  # (B, n_augment, C, T)


class EnhancedTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: torch.Tensor = None,
        use_focal: bool = True,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        mixup_alpha: float = 0.2
    ):
        self.model = model.to(device)
        self.device = device
        self.mixup_alpha = mixup_alpha

        if use_focal:
            self.criterion = FocalLoss(
                alpha=class_weights.to(device) if class_weights is not None else None,
                gamma=focal_gamma,
                label_smoothing=label_smoothing
            )
        else:
            self.criterion = nn.CrossEntropyLoss(
                weight=class_weights.to(device) if class_weights is not None else None,
                label_smoothing=label_smoothing
            )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.use_amp = (device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def train_epoch(self, dataloader: DataLoader) -> tuple:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(self.device, non_blocking=True)
            y_batch = y_batch.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # Mixup augmentation
            if self.mixup_alpha > 0 and self.model.training:
                x_batch, y_a, y_b, lam = mixup_data(x_batch, y_batch, self.mixup_alpha)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    logits = self.model(x_batch)
                    loss = mixup_criterion(self.criterion, logits, y_a, y_b, lam)
            else:
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    logits = self.model(x_batch)
                    loss = self.criterion(logits, y_batch)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * len(y_batch)
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_batch.detach().cpu().numpy())

        avg_loss = total_loss / len(dataloader.dataset)
        acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return avg_loss, acc, macro_f1

    def evaluate(self, dataloader: DataLoader, tta: bool = False, tta_pipeline=None) -> tuple:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_probs = []

        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    if tta and tta_pipeline is not None:
                        # TTA: generate augmented views, average predictions
                        B, C, T = x_batch.shape
                        augmented = tta_pipeline(x_batch)  # (B, n_aug, C, T)
                        n_aug = augmented.shape[1]

                        all_logits = []
                        for a in range(n_aug):
                            logits_a = self.model(augmented[:, a])
                            all_logits.append(logits_a)
                        logits = torch.stack(all_logits, dim=1).mean(dim=1)  # Average logits
                    else:
                        logits = self.model(x_batch)

                    loss = self.criterion(logits, y_batch)

                total_loss += loss.item() * len(y_batch)
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy()

                all_preds.extend(preds)
                all_targets.extend(y_batch.detach().cpu().numpy())
                all_probs.append(probs)

        avg_loss = total_loss / len(dataloader.dataset)
        acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return avg_loss, acc, macro_f1, np.array(all_targets), np.array(all_preds), np.vstack(all_probs)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 30,
        patience: int = 7
    ) -> dict:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        best_val_f1 = -1.0
        best_model_weights = None
        patience_counter = 0
        history = {"train_loss": [], "train_acc": [], "train_f1": [], "val_loss": [], "val_acc": [], "val_f1": []}

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            t_loss, t_acc, t_f1 = self.train_epoch(train_loader)
            v_loss, v_acc, v_f1, _, _, _ = self.evaluate(val_loader)
            scheduler.step()

            history["train_loss"].append(t_loss)
            history["train_acc"].append(t_acc)
            history["train_f1"].append(t_f1)
            history["val_loss"].append(v_loss)
            history["val_acc"].append(v_acc)
            history["val_f1"].append(v_f1)

            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Loss: {t_loss:.4f} | Acc: {t_acc*100:.2f}% | F1: {t_f1:.4f} || "
                  f"Val Loss: {v_loss:.4f} | Acc: {v_acc*100:.2f}% | F1: {v_f1:.4f}")

            if v_f1 > best_val_f1:
                best_val_f1 = v_f1
                best_model_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[*] Early stopping at epoch {epoch} (Best Val F1: {best_val_f1:.4f})")
                    break

        total_time = time.time() - start_time
        print(f"[+] Training completed in {total_time:.2f}s (Best Val F1: {best_val_f1:.4f})")
        if best_model_weights is not None:
            self.model.load_state_dict(best_model_weights)
        return history


def compute_class_weights(y_train, num_classes):
    """Compute balanced class weights for focal loss"""
    class_counts = np.bincount(y_train, minlength=num_classes)
    total = len(y_train)
    weights = total / (num_classes * class_counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.from_numpy(weights.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description="Enhanced Application Identification Training")
    parser.add_argument("--data-path", type=str, default=str(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results" / "app_enhanced"))
    parser.add_argument("--window-m", type=int, default=60, help="Window length (60 or 120)")
    parser.add_argument("--num-models", type=int, default=3, help="Number of ensemble models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--use-attention", action="store_true", help="Use SE attention InceptionTime")
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--depth-per-block", type=int, default=3)
    parser.add_argument("--speed-invariant", action="store_true", help="Use speed-invariant features")
    parser.add_argument("--apply-revin", action="store_true", help="Apply per-window RevIN normalization")
    parser.add_argument("--include-nonvpn", action="store_true", help="Train on VPN + Non-VPN combined")
    parser.add_argument("--tta", action="store_true", help="Use test-time augmentation")
    parser.add_argument("--tta-augments", type=int, default=5, help="Number of TTA augmentations")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ENHANCED APPLICATION IDENTIFICATION TRAINING")
    print(f"Window: {args.window_m}s | Models: {args.num_models} | Epochs: {args.epochs}")
    print(f"Focal Loss: γ={args.focal_gamma} | Label Smoothing: {args.label_smoothing} | Mixup: α={args.mixup_alpha}")
    print(f"Speed-invariant: {args.speed_invariant} | RevIN: {args.apply_revin} | Include Non-VPN: {args.include_nonvpn}")
    print(f"Attention: {args.use_attention} | Blocks: {args.num_blocks} | TTA: {args.tta} ({args.tta_augments} augments)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[+] Device: {device}")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)}")

    # Load dataset and un-normalize back to raw Table III features first (Zero Leakage!)
    print(f"\n[*] Loading dataset from {args.data_path}...")
    data = np.load(args.data_path, allow_pickle=True)
    X_raw = unnormalize_table3_tensor(data["X"], data["mean"], data["std"])
    y_app = data["y_app"]
    y_vpn = data["y_vpn"]
    countries = data["countries"]

    print(f"[+] Un-normalized raw dataset shape: {X_raw.shape}")
    print(f"[+] Applications: {len(set(y_app))} classes")
    print(f"[+] VPN: {(y_vpn == 'VPN').sum()} | Non-VPN: {(y_vpn == 'Non_VPN').sum()}")

    # Apply speed-invariant / RevIN transforms consistently to raw Table III features
    if args.speed_invariant or args.apply_revin:
        print(f"[*] Applying raw tensor transforms (speed_invariant={args.speed_invariant}, apply_revin={args.apply_revin})...")
        X_raw = transform_raw_table3_tensor(
            X_raw,
            speed_invariant=args.speed_invariant,
            apply_revin=args.apply_revin,
        )

    # Filter data based on VPN/Non-VPN inclusion
    if args.include_nonvpn:
        vpn_mask = np.ones(len(y_vpn), dtype=bool)
        print("[+] Using VPN + Non-VPN combined training")
    else:
        vpn_mask = (y_vpn == "VPN")
        print("[+] Using VPN-only training")

    X_all = X_raw[vpn_mask]
    y_all_apps = y_app[vpn_mask]
    all_countries = countries[vpn_mask]

    unique_apps = sorted([str(c) for c in set(y_all_apps)])
    app_to_id = {name: i for i, name in enumerate(unique_apps)}
    y_all_ids = np.array([app_to_id[str(name)] for name in y_all_apps], dtype=np.int64)

    print(f"[+] Total Samples: {len(X_all)} across {len(unique_apps)} apps: {unique_apps}")

    # Capture-disjoint split: Train/Val = Canada+England, Test = Japan
    train_val_mask = (all_countries != "Japan")
    test_mask = (all_countries == "Japan")

    X_train_val = X_all[train_val_mask]
    y_train_val = y_all_ids[train_val_mask]
    X_test = X_all[test_mask]
    y_test = y_all_ids[test_mask]

    # Stratified train/val split FIRST, then compute stats ONLY on X_train!
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20, random_state=42, stratify=y_train_val
    )

    mean_vals, std_vals = compute_global_normalization_stats(X_train)
    print(f"[+] Computed STRICT Train-only normalization stats (mean shape: {mean_vals.shape})")

    X_train = apply_normalization(X_train, mean_vals, std_vals)
    X_val = apply_normalization(X_val, mean_vals, std_vals)
    X_test = apply_normalization(X_test, mean_vals, std_vals)

    print(f"[+] Split: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    # Compute class weights
    class_weights = compute_class_weights(y_train, len(unique_apps))
    print(f"[+] Class weights: {class_weights.numpy().round(3)}")

    pin_mem = (device.type == "cuda")
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem)

    # TTA pipeline
    tta_pipeline = AugmentationPipeline(
        noise_std=0.01, warp_sigma=0.2, dropout_p=0.1, n_augment=args.tta_augments
    ) if args.tta else None

    # Ensemble training
    all_test_probs = []
    all_test_preds = []
    ensemble_models = []

    for model_idx in range(args.num_models):
        print(f"\n{'='*80}")
        print(f"TRAINING ENSEMBLE MODEL {model_idx + 1}/{args.num_models}")
        print(f"{'='*80}")

        # Set different seed for each model
        seed = 42 + model_idx * 100
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Create model via shared factory
        model = build_inception_model(
            in_channels=43,
            num_classes=len(unique_apps),
            num_blocks=args.num_blocks,
            depth_per_block=args.depth_per_block,
            nb_filters=32,
            dropout=0.2,
            use_attention=args.use_attention,
        )

        trainer = EnhancedTrainer(
            model=model,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=1e-4,
            class_weights=class_weights,
            use_focal=True,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            mixup_alpha=args.mixup_alpha
        )

        trainer.fit(train_loader, val_loader, epochs=args.epochs, patience=args.patience)

        # Evaluate on test set with TTA
        _, _, _, targets, preds, probs = trainer.evaluate(test_loader, tta=args.tta, tta_pipeline=tta_pipeline)
        all_test_probs.append(probs)
        all_test_preds.append(preds)
        ensemble_models.append(model.state_dict())

        # Save individual model
        torch.save(model.state_dict(), out_dir / f"app_model_ensemble_{model_idx}.pt")

        acc = accuracy_score(targets, preds)
        f1 = f1_score(targets, preds, average="macro", zero_division=0)
        print(f"Model {model_idx} Test: Acc={acc*100:.2f}% | Macro F1={f1:.4f}")

    # Ensemble prediction (average PROBABILITIES, not weights!)
    print(f"\n{'='*80}")
    print("ENSEMBLE EVALUATION (Averaged Softmax Probabilities)")
    print(f"{'='*80}")

    ensemble_probs = np.mean(all_test_probs, axis=0)
    ensemble_preds = np.argmax(ensemble_probs, axis=1)

    acc = accuracy_score(y_test, ensemble_preds)
    macro_f1 = f1_score(y_test, ensemble_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, ensemble_preds, average="weighted", zero_division=0)
    prec = precision_score(y_test, ensemble_preds, average="macro", zero_division=0)
    rec = recall_score(y_test, ensemble_preds, average="macro", zero_division=0)

    print(f"Ensemble Test Results:")
    print(f"  Accuracy:    {acc*100:.2f}%")
    print(f"  Macro F1:    {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")
    print(f"  Precision:   {prec:.4f}")
    print(f"  Recall:      {rec:.4f}")

    # Per-class metrics
    print(f"\nPer-Class Report:")
    print(classification_report(y_test, ensemble_preds, target_names=unique_apps, zero_division=0))

    # Save results
    results = {
        "ensemble_accuracy": float(acc),
        "ensemble_macro_f1": float(macro_f1),
        "ensemble_weighted_f1": float(weighted_f1),
        "ensemble_precision": float(prec),
        "ensemble_recall": float(rec),
        "num_models": args.num_models,
        "window_seconds": args.window_m,
        "classes": unique_apps,
        "individual_model_accuracies": [float(accuracy_score(y_test, p)) for p in all_test_preds],
        "config": vars(args)
    }

    with open(out_dir / "ensemble_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save ensemble as list of model checkpoints (for probability averaging at inference)
    ensemble_checkpoints = {
        "models": [f"app_model_ensemble_{i}.pt" for i in range(args.num_models)],
        "mean": mean_vals,
        "std": std_vals,
        "classes": unique_apps,
        "config": vars(args)
    }
    torch.save(ensemble_checkpoints, out_dir / "app_model_ensemble.pt")

    print(f"\n[+] All results saved to {out_dir}")
    print(f"[+] Ensemble checkpoint: {out_dir / 'app_model_ensemble.pt'}")


if __name__ == "__main__":
    main()