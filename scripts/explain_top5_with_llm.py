# This is Rule based + Heularstic model checkout
"""
End-to-End Top-5 Feature Extraction (Binary + Application) & LLM Interpreter
Location: scripts/explain_top5_with_llm.py

Runs Binary VPN detection and Application detection on a PCAP file,
collects Accuracy, F1-score, and the Top-5 raw Table III features from 1D-CAM
for BOTH stages, passes them to the local LLM (SmolLM2-135M-Instruct), and prints
the structured natural-language output with exact raw feature names.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline.tiered_classifier import TieredClassifier


def main():
    parser = argparse.ArgumentParser(
        description="Extract Binary & Application Accuracy/F1 + Top-5 raw features and generate LLM report."
    )
    parser.add_argument(
        "pcap_path",
        help="Path to target .pcap or .pcapng capture file.",
    )
    parser.add_argument("--gt-vpn", default="auto", help="Optional Binary ground truth: VPN, Non_VPN, or auto.")
    parser.add_argument("--gt-app", default="auto", help="Optional App ground truth: e.g. Youtube, or auto.")
    parser.add_argument("--suite", default="zenodo", choices=["zenodo", "iscx"], help="Model suite to use.")
    parser.add_argument("--out", default=None, help="Output directory (default: results/tiered_eval).")
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic template without loading SmolLM2.")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else ROOT_DIR / "results" / "tiered_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    classifier = TieredClassifier(model_suite=args.suite, enable_llm=not args.no_llm)
    verdict = classifier.classify_pcap(
        args.pcap_path,
        output_dir=str(out_dir),
        model_suite=args.suite,
        ground_truth_vpn=args.gt_vpn,
        ground_truth_app=args.gt_app,
        verbose=False,
    )

    llm_input = classifier.llm_explainer.build_llm_input_payload(verdict)
    if args.no_llm:
        llm_output = classifier.llm_explainer._generate_deterministic_fallback(verdict)
    else:
        llm_output = verdict.get("llm_explanation") or classifier.llm_explainer.generate_explanation(verdict)

    print("\n" + "=" * 80)
    print("LLM INPUT PAYLOAD (BINARY + APPLICATION METRICS & TOP-5 RAW FEATURES)")
    print("=" * 80)
    print(json.dumps(llm_input, indent=2))

    print("\n" + "=" * 80)
    print("FINAL LLM OUTPUT")
    print("=" * 80)
    print(llm_output)
    print("=" * 80)

    stem = Path(args.pcap_path).stem
    json_out = out_dir / f"{stem}_llm_top5_report.json"
    md_out = out_dir / f"{stem}_llm_top5_report.md"

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"llm_input": llm_input, "llm_output": llm_output}, f, indent=2)
    md_out.write_text(llm_output + "\n", encoding="utf-8")

    print(f"\n[+] Saved JSON payload + output to: {json_out}")
    print(f"[+] Saved Markdown output to:      {md_out}")


if __name__ == "__main__":
    main()
