"""
Unit Test: InceptionTime Architecture Forward & Backward Verification
Location: tests/test_model_forward.py
"""

import sys
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.inception_time import InceptionTime

print("=" * 60)
print("TEST: InceptionTime Architecture Verification")
print("=" * 60)

batch_size = 16
in_channels = 43
seq_len = 60
num_classes = 17

x = torch.randn(batch_size, in_channels, seq_len)
y = torch.randint(0, num_classes, (batch_size,))

model = InceptionTime(
    in_channels=in_channels,
    num_classes=num_classes,
    num_blocks=2,
    depth_per_block=3,
    nb_filters=32
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Model Parameters:     {total_params:,}")
print(f"Trainable Model Parameters: {trainable_params:,}")

# Forward pass
logits = model(x)
print(f"Input Tensor Shape:  {x.shape}")
print(f"Output Logits Shape: {logits.shape} (Expected: ({batch_size}, {num_classes}))")
assert logits.shape == (batch_size, num_classes), f"Output shape mismatch: {logits.shape}"

# Backward pass
loss_fn = torch.nn.CrossEntropyLoss()
loss = loss_fn(logits, y)
loss.backward()
print(f"Initial Cross-Entropy Loss: {loss.item():.4f}")
print("\n[+] VALIDATION PASSED: InceptionTime forward and backward passes verified!")
