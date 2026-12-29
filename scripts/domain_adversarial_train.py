# This is Rule based + Heularstic model checkout
"""
Domain-Adversarial Training for Cross-Geographic Generalization
Location: scripts/domain_adversarial_train.py

Addresses the domain shift problem (Train: Canada+England → Test: Japan)
by learning domain-invariant features using Gradient Reversal Layer (GRL)
+ Adaptive BatchNorm (AdaBN) for target domain adaptation.

Based on: Ganin et al., "Domain-Adversarial Training of Neural Networks" (JMLR 2016)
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


class GradientReversalFunction(torch.autograd.Function):
    """Gradient Reversal Layer (GRL) - reverses gradients during backprop"""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    """GRL module with adaptive alpha scheduling"""
    def __init__(self):
        super().__init__()
        self.alpha = 1.0

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha):
        self.alpha = alpha


class DomainClassifier(nn.Module):
    """Domain classifier to distinguish source (Canada+England) vs target (Japan)"""
    def __init__(self, feature_dim, hidden_dim=256, num_domains=2):
        super().__init__()
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_domains)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        return self.fc3(x)


class AdaBNModule(nn.Module):
    """
    Adaptive BatchNorm: maintains running stats for target domain.
    During training: uses source stats
    During target inference: updates running stats with target data
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('target_mean', torch.zeros(num_features))
        self.register_buffer('target_var', torch.ones(num_features))
        self.adaptation_mode = False

    def forward(self, x):
        # x: (B, C, T) - apply BN per channel
        if self.training or not self.adaptation_mode:
            # Standard BN during training or when not adapting
            return F.batch_norm(
                x, self.running_mean, self.running_var,
                None, None, True, self.momentum, self.eps
            )
        else:
            # Adaptation mode: update target stats
            # Compute batch stats
            batch_mean = x.mean(dim=(0, 2))
            batch_var = x.var(dim=(0, 2), unbiased=False)

            # Update target running stats
            self.target_mean = (1 - self.momentum) * self.target_mean + self.momentum * batch_mean.detach()
            self.target_var = (1 - self.momentum) * self.target_var + self.momentum * batch_var.detach()

            # Normalize with target stats
            return (x - self.target_mean.view(1, -1, 1)) / torch.sqrt(self.target_var.view(1, -1, 1) + self.eps)

    def enable_adaptation(self):
        self.adaptation_mode = True

    def disable_adaptation(self):
        self.adaptation_mode = False


class DANNModel(nn.Module):
    """Domain-Adversarial Neural Network with AdaBN support"""
    def __init__(
        self,
        in_channels=43,
        num_classes=17,
        num_blocks=2,
        depth_per_block=3,
        nb_filters=32,
        kernel_sizes=[9, 19, 39],
        bottleneck_size=32,
        dropout=0.2
    ):
        super().__init__()

        # Feature extractor (InceptionTime or Attention backbone)
        self.feature_extractor = build_inception_model(
            in_channels=in_channels,
            num_classes=128,
            num_blocks=num_blocks,
            depth_per_block=depth_per_block,
            nb_filters=nb_filters,
            kernel_sizes=kernel_sizes,
            bottleneck_size=bottleneck_size,
            dropout=dropout,
            use_attention=False,
        )

        # Remove the final FC layer, use features after GAP
        self.feature_dim = self.feature_extractor.fc.in_features
        self.feature_extractor.fc = nn.Identity()

        # Task classifier (Application identification)
        self.task_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes)
        )

        # Domain classifier with GRL
        self.grl = GradientReversalLayer()
        self.domain_classifier = DomainClassifier(self.feature_dim)

    def forward(self, x, alpha=1.0):
        # Extract features
        features = self.feature_extractor(x)  # (B, feature_dim)

        # Task prediction
        task_logits = self.task_classifier(features)

        # Domain prediction (with GRL)
        self.grl.set_alpha(alpha)
        reversed_features = self.grl(features)
        domain_logits = self.domain_classifier(reversed_features)

        return task_logits, domain_logits, features

    def extract_features(self, x):
        """Extract features without classification heads"""
        return self.feature_extractor(x)

    def predict_task(self, x):
        """Task prediction only"""
        features = self.feature_extractor(x)
        return self.task_classifier(features)


class DANNTrainer:
    def __init__(
        self,
        model,
        device,
        lr=1e-3,
        weight_decay=1e-4,
        domain_weight=1.0,
        class_weights=None
    ):
        self.model = model.to(device)
        self.device = device
        self.domain_weight = domain_weight

        # Task loss (with class weights for imbalance)
        if class_weights is not None:
            self.task_criterion = nn.CrossEntropyLoss(
                weight=class_weights.to(device),
                label_smoothing=0.1
            )
        else:
            self.task_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        self.domain_criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        self.use_amp = (device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def train_epoch(self, source_loader, target_loader, epoch, max_epochs):
        """Train on source (labeled) + target (unlabeled) domains"""
        self.model.train()

        # Alpha scheduling: gradually increase from 0 to 1
        p = epoch / max_epochs
        alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0  # Sigmoid schedule

        total_task_loss = 0
        total_domain_loss = 0
        total_samples = 0

        # Use iterators for paired source/target batches
        target_iter = iter(target_loader)

        for x_source, y_source in source_loader:
            x_source = x_source.to(self.device, non_blocking=True)
            y_source = y_source.to(self.device, non_blocking=True)

            # Get target batch (cycle if needed)
            try:
                x_target, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                x_target, _ = next(target_iter)
            x_target = x_target.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            batch_size = x_source.shape[0]

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                # Source: task + domain loss
                task_logits_s, domain_logits_s, _ = self.model(x_source, alpha)
                task_loss = self.task_criterion(task_logits_s, y_source)
                domain_labels_s = torch.zeros(batch_size, dtype=torch.long, device=self.device)  # Source = 0
                domain_loss_s = self.domain_criterion(domain_logits_s, domain_labels_s)

                # Target: domain loss only (no labels)
                _, domain_logits_t, _ = self.model(x_target, alpha)
                domain_labels_t = torch.ones(x_target.shape[0], dtype=torch.long, device=self.device)  # Target = 1
                domain_loss_t = self.domain_criterion(domain_logits_t, domain_labels_t)

                # Combined domain loss
                domain_loss = (domain_loss_s + domain_loss_t) / 2

                # Total loss
                total_loss = task_loss + self.domain_weight * domain_loss

            if self.use_amp:
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total_loss.backward()
                self.optimizer.step()

            total_task_loss += task_loss.item() * batch_size
            total_domain_loss += domain_loss.item() * batch_size
            total_samples += batch_size

        return total_task_loss / total_samples, total_domain_loss / total_samples

    def evaluate(self, loader, alpha=1.0):
        """Evaluate on task classification"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    task_logits, _, _ = self.model(x_batch, alpha)
                    loss = self.task_criterion(task_logits, y_batch)

                total_loss += loss.item() * len(y_batch)
                preds = torch.argmax(task_logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(y_batch.cpu().numpy())

        avg_loss = total_loss / len(loader.dataset)
        acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return avg_loss, acc, macro_f1, np.array(all_targets), np.array(all_preds)

    def fit(self, source_loader, target_loader, val_loader, epochs=50, patience=10):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)

        best_val_f1 = -1
        best_weights = None
        patience_counter = 0
        history = {"train_task_loss": [], "train_domain_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            # Training
            task_loss, domain_loss = self.train_epoch(source_loader, target_loader, epoch, epochs)

            # Validation
            val_loss, val_acc, val_f1, _, _ = self.evaluate(val_loader)

            scheduler.step()

            history["train_task_loss"].append(task_loss)
            history["train_domain_loss"].append(domain_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)

            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Task Loss: {task_loss:.4f} | Domain Loss: {domain_loss:.4f} || "
                  f"Val Loss: {val_loss:.4f} | Acc: {val_acc*100:.2f}% | F1: {val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch} (Best Val F1: {best_val_f1:.4f})")
                    break

        print(f"DANN Training completed in {time.time() - start_time:.1f}s (Best Val F1: {best_val_f1:.4f})")
        if best_weights:
            self.model.load_state_dict(best_weights)
        return history


def compute_class_weights(y_train, num_classes):
    class_counts = np.bincount(y_train, minlength=num_classes)
    total = len(y_train)
    weights = total / (num_classes * class_counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.from_numpy(weights.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description="Domain-Adversarial Training for VPN App Classification")
    parser.add_argument("--data-path", type=str, default=str(ROOT_DIR / "data" / "processed" / "table3_dataset_m60.npz"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "results" / "dann_training"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--domain-weight", type=float, default=1.0)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--depth-per-block", type=int, default=3)
    parser.add_argument("--include-nonvpn", action="store_true", help="Train on VPN + Non-VPN combined")
    parser.add_argument("--speed-invariant", action="store_true", help="Use speed-invariant features")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DOMAIN-ADVERSARIAL TRAINING (DANN) FOR VPN APP CLASSIFICATION")
    print("Source: Canada + England | Target: Japan (Unlabeled)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Device: {device}")

    # Load dataset and un-normalize back to raw Table III features first
    print(f"\n[*] Loading dataset from {args.data_path}...")
    data = np.load(args.data_path, allow_pickle=True)
    X_raw = unnormalize_table3_tensor(data["X"], data["mean"], data["std"])
    if args.speed_invariant:
        X_raw = transform_raw_table3_tensor(X_raw, speed_invariant=True)
    y_app = data["y_app"]
    y_vpn = data["y_vpn"]
    countries = data["countries"]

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

    # SPLIT 1: Source domain (Canada + England) - LABELED
    source_mask = np.isin(all_countries, ["Canada", "England"])
    X_source = X_all[source_mask]
    y_source = y_all_ids[source_mask]

    # SPLIT 2: Target domain (Japan) - UNLABELED for domain adaptation
    target_mask = (all_countries == "Japan")
    X_target = X_all[target_mask]
    y_target = y_all_ids[target_mask]  # Only used for final evaluation

    print(f"[+] Source (Labeled): {len(X_source)} samples")
    print(f"[+] Target (Unlabeled for DA): {len(X_target)} samples")

    # Source train/val split
    X_src_train, X_src_val, y_src_train, y_src_val = train_test_split(
        X_source, y_source, test_size=0.2, random_state=42, stratify=y_source
    )

    # Compute normalization stats strictly on source training data
    mean_vals, std_vals = compute_global_normalization_stats(X_src_train)
    print(f"[+] Computed source-train-only normalization stats (mean shape: {mean_vals.shape})")

    # Apply source-only normalization to ALL splits
    X_src_train = apply_normalization(X_src_train, mean_vals, std_vals)
    X_src_val = apply_normalization(X_src_val, mean_vals, std_vals)
    X_target = apply_normalization(X_target, mean_vals, std_vals)

    pin_mem = (device.type == "cuda")
    source_train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_src_train), torch.from_numpy(y_src_train)),
        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=pin_mem
    )
    source_val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_src_val), torch.from_numpy(y_src_val)),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
    )
    target_train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_target), torch.zeros(len(X_target))),
        batch_size=args.batch_size, shuffle=True, drop_last=False, num_workers=0, pin_memory=pin_mem
    )
    target_test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_target), torch.from_numpy(y_target)),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
    )

    # Class weights for source domain
    class_weights = compute_class_weights(y_src_train, len(unique_apps))

    # Build DANN model
    model = DANNModel(
        in_channels=43,
        num_classes=len(unique_apps),
        num_blocks=args.num_blocks,
        depth_per_block=args.depth_per_block,
        nb_filters=32,
        dropout=0.2
    )

    trainer = DANNTrainer(
        model=model,
        device=device,
        lr=args.learning_rate,
        weight_decay=1e-4,
        domain_weight=args.domain_weight,
        class_weights=class_weights
    )

    print("\n" + "=" * 80)
    print("TRAINING DANN MODEL")
    print("=" * 80)

    trainer.fit(source_train_loader, target_train_loader, source_val_loader, epochs=args.epochs, patience=8)

    # Evaluate on source validation BEFORE target-only BN adaptation
    _, src_val_acc, src_val_f1, _, _ = trainer.evaluate(source_val_loader)
    print(f"\nSource Val (Canada+England): Acc={src_val_acc*100:.2f}% | F1={src_val_f1:.4f}")

    # AdaBN Adaptation: Update target domain BatchNorm running stats
    print("\n[*] Running AdaBN adaptation on target domain...")
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.reset_running_stats()
            module.train()
    with torch.no_grad():
        for x_batch, _ in target_train_loader:
            x_batch = x_batch.to(device)
            _ = model(x_batch, alpha=0.0)
    model.eval()

    # Final evaluation on TARGET domain (Japan)
    print("\n" + "=" * 80)
    print("FINAL EVALUATION ON TARGET DOMAIN (JAPAN)")
    print("=" * 80)

    _, test_acc, test_f1, targets, preds = trainer.evaluate(target_test_loader)

    print(f"Target Domain Test Results:")
    print(f"  Accuracy:    {test_acc*100:.2f}%")
    print(f"  Macro F1:    {test_f1:.4f}")

    print(f"\nPer-Class Report:")
    print(classification_report(targets, preds, target_names=unique_apps, zero_division=0))

    # Save model
    torch.save(model.state_dict(), out_dir / "dann_model.pt")

    # Save results
    results = {
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "source_val_accuracy": float(src_val_acc),
        "source_val_f1": float(src_val_f1),
        "num_classes": len(unique_apps),
        "classes": unique_apps,
        "config": vars(args)
    }
    with open(out_dir / "dann_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[+] Results saved to {out_dir}")


if __name__ == "__main__":
    main()