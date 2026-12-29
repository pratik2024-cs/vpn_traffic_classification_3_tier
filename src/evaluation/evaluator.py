"""
Model Evaluation and Metric Analysis Module
Location: src/evaluation/evaluator.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import json


class ClassificationEvaluator:
    def __init__(self, class_names: List[str]):
        self.class_names = class_names

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Computes the complete DRDO/IEEE metric suite:
        - Accuracy
        - Macro-Averaged F1 (crucial for class imbalance)
        - Weighted F1
        - Per-class precision, recall, and F1
        - Confusion Matrix
        """
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        
        report_dict = classification_report(
            y_true,
            y_pred,
            target_names=[self.class_names[i] for i in sorted(np.unique(np.concatenate([y_true, y_pred])))],
            output_dict=True,
            zero_division=0
        )
        
        cm = confusion_matrix(y_true, y_pred)

        results = {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "detailed_report": report_dict,
            "confusion_matrix": cm.tolist()
        }
        return results

    def print_summary(self, results: Dict[str, Any], task_title: str = "Evaluation Summary"):
        print("\n" + "=" * 70)
        print(f"TASK: {task_title}")
        print("=" * 70)
        print(f"Overall Accuracy: {results['accuracy'] * 100:.2f}%")
        print(f"Macro-F1 Score:   {results['macro_f1']:.4f}")
        print(f"Weighted-F1:      {results['weighted_f1']:.4f}")
        print("\n--- Per-Class Performance ---")
        
        for cls_name, metrics in results['detailed_report'].items():
            if isinstance(metrics, dict):
                p = metrics.get('precision', 0.0)
                r = metrics.get('recall', 0.0)
                f = metrics.get('f1-score', 0.0)
                sup = metrics.get('support', 0)
                print(f"  {cls_name:22s} | Prec: {p:.4f} | Rec: {r:.4f} | F1: {f:.4f} | Support: {sup}")
        print("=" * 70 + "\n")
