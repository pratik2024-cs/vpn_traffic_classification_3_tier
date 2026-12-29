"""
Training Engine for InceptionTime Network Traffic Classifier
Location: src/training/trainer.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, Tuple, Optional
from sklearn.metrics import f1_score, accuracy_score


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        Validation of Hyperparameters:
        - learning_rate (1e-3): Standard optimal rate for AdamW on InceptionTime architectures.
        - weight_decay (1e-4): L2 regularization prevents convolutional filter co-adaptation.
        - class_weights: Balances CrossEntropy loss across rare vs voluminous application classes.
        - device: Automatically routes tensors to RTX 2050 CUDA cores when available.
        """
        self.model = model.to(device)
        self.device = device
        
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()
            
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.use_amp = (device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float, float]:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(self.device, non_blocking=True)
            y_batch = y_batch.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                # x_batch expected shape: (B, Channels=4, Length=100)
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

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    logits = self.model(x_batch)
                    loss = self.criterion(logits, y_batch)

                total_loss += loss.item() * len(y_batch)
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(y_batch.detach().cpu().numpy())

        avg_loss = total_loss / len(dataloader.dataset)
        acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return avg_loss, acc, macro_f1, np.array(all_targets), np.array(all_preds)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 30,
        patience: int = 7
    ) -> Dict[str, Any]:
        """
        Executes complete training loop with Early Stopping monitoring validation Macro-F1.
        """
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        best_val_f1 = -1.0
        best_model_weights = None
        patience_counter = 0
        history = {"train_loss": [], "train_acc": [], "train_f1": [], "val_loss": [], "val_acc": [], "val_f1": []}

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            t_loss, t_acc, t_f1 = self.train_epoch(train_loader)
            v_loss, v_acc, v_f1, _, _ = self.evaluate(val_loader)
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
                    print(f"[*] Early stopping triggered at epoch {epoch} (Best Val F1: {best_val_f1:.4f})")
                    break

        total_time = time.time() - start_time
        print(f"[+] Training completed in {total_time:.2f}s (Best Val F1: {best_val_f1:.4f})")
        if best_model_weights is not None:
            self.model.load_state_dict(best_model_weights)
        return history
