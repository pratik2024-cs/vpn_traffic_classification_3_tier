"""
Unit Test: Flow Extraction on a Single Raw PCAPNG Capture
Location: tests/test_flow_extraction.py
"""

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.flow_extractor import FlowTimeSeriesExtractor
import numpy as np

# Test with one raw PCAPNG file from the author dataset
test_pcap = r"C:\Users\anilh\project\time_series\data\raw\Dataset\Canada\VPN\Youtube_VPN_1.5hr_Canada_anon.pcapng"

print("=" * 60)
print("TEST: Extracting Flows from Single Raw PCAPNG")
print(f"File: {test_pcap}")
print("=" * 60)

extractor = FlowTimeSeriesExtractor(sequence_length=100, min_packets_per_flow=10)
# Extract only 5 flows to quickly validate parser functionality and tensor dimensions
flows = extractor.extract_from_pcap(test_pcap, max_flows=5)

print(f"\n[+] Successfully extracted {len(flows)} flows!")
if len(flows) > 0:
    sample = flows[0]
    print(f"Sample Window Shape: {sample.shape} (Expected: (100, 4))")
    print(f"Channels: [Signed_Length, Scaled_IAT, Cum_Volume, Direction]")
    print(f"First 3 Packets Features:\n{sample[:3, :]}")
    assert sample.shape == (100, 4), f"Unexpected shape {sample.shape}"
    print("\n[+] VALIDATION PASSED: Flow extractor works correctly on raw PCAPNG dataset!")
else:
    print("\n[!] No flows extracted. Check file existence or format.")
