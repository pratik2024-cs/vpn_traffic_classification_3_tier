"""
Execution Script: 01_inspect_dataset.py
Runs Stage 1 of the Reproduction Pipeline:
Validates raw PCAPNG files, classifies them into categories and application classes,
and outputs a complete manifest report.
"""

import sys
import os
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.pcap_inspector import scan_dataset, generate_inventory_report
import json

DATASET_ROOT = r"C:\Users\anilh\project\time_series\data\raw\Dataset"
OUTPUT_DIR = ROOT_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STAGE 1: PCAP DATASET INSPECTION & VALIDATION AUDIT")
print(f"Target Directory: {DATASET_ROOT}")
print("=" * 70)

df = scan_dataset(DATASET_ROOT)
csv_out = OUTPUT_DIR / "dataset_manifest.csv"
df.to_csv(csv_out, index=False)
print(f"\n[+] Manifest saved to: {csv_out}")

report = generate_inventory_report(df)
json_out = OUTPUT_DIR / "dataset_summary.json"
with open(json_out, "w") as f:
    json.dump(report, f, indent=2)
print(f"[+] Summary statistics saved to: {json_out}\n")

print(f"Total PCAP Files Found: {report['total_files']}")
print(f"Total Raw Dataset Size: {report['total_size_gb']} GB")
print("\n--- Geographic Breakdown (Captures per Country) ---")
for country, count in report['countries'].items():
    print(f"  {country:15s}: {count:3d} captures")

print("\n--- Traffic Encapsulation ---")
for vpn_type, count in report['vpn_distribution'].items():
    print(f"  {vpn_type:15s}: {count:3d} captures")

print("\n--- Application Categories ---")
for cat, count in report['categories'].items():
    print(f"  {cat:15s}: {count:3d} captures")

print("\n--- Application Classes ---")
for app, count in report['applications'].items():
    print(f"  {app:20s}: {count:3d} captures")

if report['unmatched_apps']:
    print(f"\n[!] WARNING: {len(report['unmatched_apps'])} files could not be mapped:")
    for f in report['unmatched_apps']:
        print(f"    - {f}")
else:
    print("\n[+] SUCCESS: 100% of PCAP files successfully mapped to target applications!")
print("=" * 70)
