# This is Rule based + Heularstic model checkout
import sys
import os
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline.tiered_classifier import TieredClassifier

pcap = r"C:\Users\anilh\project\entropy_calcuation_pcap\vpn_video1_pcap.pcapng"
print(">>> Starting TieredClassifier initialization...")
t0 = time.time()
clf = TieredClassifier()
print(f">>> Initialized in {time.time() - t0:.2f}s")

print(f">>> Classifying: {pcap}")
t1 = time.time()
res = clf.classify_pcap(pcap)
print(f">>> Classification completed in {time.time() - t1:.2f}s")
print(f">>> Final Verdict       : {res['final_verdict']}")
print(f">>> Execution Path      : {res['execution_path']}")
print(f">>> Application Detected: {res['application_detected']} ({res['application_confidence']}%)")
print(f">>> Tier 1 Verdict      : {res['tier1_rule_based']['verdict']}")
print(f">>> Tier 2 Verdict      : {res['tier2_heuristic_based']['verdict']}")
print(">>> Explainability Narrative:")
for line in res["explainability_narrative"]:
    print(f"    {line}")
