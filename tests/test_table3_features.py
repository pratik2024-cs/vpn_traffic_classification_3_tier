"""
Unit Test: Table III Feature Extraction Verification
Location: tests/test_table3_features.py
"""

import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing.flow_filter import FlowFilterExtractor
from src.features.feature_constructor import Table3FeatureConstructor

test_pcap = r"C:\Users\anilh\project\time_series\data\raw\Dataset\Canada\VPN\Youtube_VPN_1.5hr_Canada_anon.pcapng"

print("=" * 70)
print("TEST: Table III (43 Features) & Flow Filtering on Single PCAPNG")
print(f"Target: {test_pcap}")
print("=" * 70)

# Stage 1: Single largest flow extraction
flow_filter = FlowFilterExtractor()
df_flow = flow_filter.extract_largest_flow_tshark(test_pcap)
print(f"[+] Total packets in largest flow: {len(df_flow)}")
print(f"    Columns: {list(df_flow.columns)}")
print(f"    Directions: {df_flow['direction'].value_counts().to_dict()}")

assert not df_flow.empty, "Extracted flow is empty!"
assert "direction" in df_flow.columns, "Missing direction column!"

# Stage 2: Feature Construction (Table III)
constructor = Table3FeatureConstructor()
instances = constructor.construct_sliding_windows(df_flow, window_seconds=60, slide_step_seconds=5)

print(f"[+] Constructed Sliding Window Instances: {instances.shape}")
print(f"    Expected Shape: (Num_Instances, Channels=43, Time=60)")
assert instances.shape[1] == 43, f"Expected 43 features, got {instances.shape[1]}"
assert instances.shape[2] == 60, f"Expected 60 seconds window, got {instances.shape[2]}"
assert not np.isnan(instances).any(), "Found NaNs in feature matrix!"

print("\nSample Features at t=0 for first instance:")
print(f"  Total Frame Length: {instances[0, 42, 0]:.1f} bytes")
print(f"  Time Delta Ratios Mean: {instances[0, 0, 0]:.4f}")
print(f"  Packet Size Ratios Mean: {instances[0, 10, 0]:.4f}")
print(f"  Accumulated Size Ratios Mean: {instances[0, 32, 0]:.4f}")

print("\n[+] SUCCESS: Table III Feature Construction and Sliding Window Pipeline Fully Verified!")
print("=" * 70)
