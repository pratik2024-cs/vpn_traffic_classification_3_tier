# This is Rule based + Heularstic model checkout
"""
Tiered Pipeline Evaluation CLI Runner
Location: scripts/evaluate_tiered_pcap.py

Executes:
1. Tier 1: Rule-Based Inspection (IANA/RFC Ports, Handshake detection, Opcode Alg 1, ACK analysis).
2. Tier 2: Heuristic Analysis (Shannon Entropy H, Structural Concentration %, JA4 TLS matching).
3. Explainability Generation: Tier 1 reason / Tier 2 reason / Dual-Tier reason.
4. InceptionTime Deep Learning Model: Application identification (inside tunnel or native) + 1D-CAM explainability.
5. Metric Matrices & Confusion Matrices for both Binary (VPN vs Non-VPN) and Application detection!
6. Multi-Modal Outputs:
   - Rich Terminal Dashboard Table + Confusion Matrix Tables
   - Structured JSON Verdict File
   - Exportable Markdown Report
"""

import sys
import os
import json
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline.tiered_classifier import TieredClassifier

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


def print_terminal_dashboard(result: dict):
    """Renders formatted terminal dashboard with metrics and confusion matrices."""
    if not HAS_RICH:
        print("\n" + "=" * 80)
        print(f"TIERED VPN & APPLICATION CLASSIFICATION REPORT: {result['pcap_file']}")
        print("=" * 80)
        print(f"Final Verdict        : {result['final_verdict']}")
        print(f"Execution Path       : {result['execution_path']}")
        print(f"Application Detected : {result['application_detected']} ({result['application_confidence']}%)")
        if result.get("overall_metrics"):
            m = result["overall_metrics"]
            print(f"Accuracy: {m['accuracy']}% | F1-Score: {m['f1_score']} | Ground Truth: {m['ground_truth']}")
            print(f"\nConfusion Matrix:\n{m['matrix_ascii']}")
        print("-" * 80)
        print("EXPLAINABILITY NARRATIVE:")
        for line in result["explainability_narrative"]:
            print(f"  {line}")
        if result.get("llm_explanation"):
            print("-" * 80)
            print("NATURAL LANGUAGE LLM ASSESSMENT (SmolLM2-135M):")
            print(result["llm_explanation"])
        print("=" * 80 + "\n")
        return

    console = Console()
    pcap_name = result["pcap_file"]
    final_verdict = result["final_verdict"]
    exec_path = result["execution_path"]
    app_detected = result["application_detected"]
    app_conf = result["application_confidence"]
    flow = result["flow_metadata"]
    gt_vpn = result.get("ground_truth_vpn")
    gt_app = result.get("ground_truth_app")

    # Header Panel
    badge_style = "bold white on red" if final_verdict == "VPN" else "bold white on green"
    console.print()
    gt_text = f" | [bold magenta]Ground Truth:[/bold magenta] {gt_vpn} ({gt_app})" if gt_vpn else ""
    console.print(Panel(
        f"[bold cyan]PCAP Capture:[/bold cyan] {pcap_name}  |  "
        f"[bold cyan]Flow:[/bold cyan] {flow['src_ip']}:{flow['src_port']} <-> {flow['dst_ip']}:{flow['dst_port']} ({flow['proto']})  |  "
        f"[{badge_style}] {final_verdict} [/{badge_style}]{gt_text}",
        title="[bold yellow]TIERED NETWORK TRAFFIC CLASSIFIER (RULES + HEURISTICS + DL)[/bold yellow]",
        expand=False
    ))

    # Diagnostics Matrix Table
    table = Table(title="Diagnostic Evaluation Matrix", show_header=True, header_style="bold magenta")
    table.add_column("Tier / Inspection Engine", style="dim", width=26)
    table.add_column("Key Metric / Parameter", width=30)
    table.add_column("Observation Value", width=34)
    table.add_column("Tier Verdict", justify="center", width=14)

    # Tier 1 Rows (Deterministic Protocol Rules)
    t1 = result["tier1_rule_based"]
    port_meta = t1["port_evaluation"]
    table.add_row(
        "[bold blue]Tier 1: Port Rules[/bold blue]",
        "Transport & Port Check",
        f"{port_meta['matched_port']}/{port_meta['transport']} ({port_meta['service']})",
        f"[bold {'green' if port_meta['verdict']=='VPN' else 'yellow'}]{port_meta['verdict']}[/]"
    )
    opcode_meta = t1["opcode_evaluation"]
    table.add_row(
        "[bold blue]Tier 1: Opcode Fingerprint[/bold blue]",
        "USENIX '22 / Protocol Opcodes",
        f"{opcode_meta['reason'][:32]}...",
        f"[bold {'green' if opcode_meta['matched'] else 'white'}]{'VPN' if opcode_meta['matched'] else 'NON-MATCH'}[/]"
    )

    # Tier 2 Rows (Probabilistic Heuristics & Indicators - Non-guarantee)
    t2 = result["tier2_heuristic_based"]
    handshake_meta = t2["handshake_evaluation"]
    p_hs = handshake_meta.get("vpn_probability", 0.50) * 100.0
    table.add_row(
        "[bold cyan]Tier 2: Handshake Gating[/bold cyan]",
        "Initial Connection Status",
        f"Captured: {handshake_meta['is_initial_connection']} (Prob: {p_hs:.0f}%)",
        "[dim]NON-GUARANTEE[/dim]"
    )
    ack_meta = t2["ack_evaluation"]
    mtu_meta = t2["mtu_evaluation"]
    p_ack = ack_meta.get("vpn_probability", 0.50) * 100.0
    p_mtu = mtu_meta.get("vpn_probability", 0.50) * 100.0
    table.add_row(
        "[bold cyan]Tier 2: ACK & MTU Clamping[/bold cyan]",
        "ACK / MSS Encapsulation",
        f"ACK: {p_ack:.0f}%, MTU: {p_mtu:.0f}%",
        "[dim]NON-GUARANTEE[/dim]"
    )
    entropy_meta = t2["entropy_evaluation"]
    p_ent = entropy_meta.get("vpn_probability_pct", 50.0)
    table.add_row(
        "[bold cyan]Tier 2: Information Density[/bold cyan]",
        "Shannon Payload Entropy (H)",
        f"{entropy_meta['avg_payload_entropy']} bits/byte (Prob: {p_ent:.1f}%)",
        f"[bold {'green' if entropy_meta['verdict']=='VPN' else 'cyan'}]{entropy_meta['likelihood_status'][:12]}[/]"
    )
    table.add_row(
        "[bold cyan]Tier 2: Structural Profile[/bold cyan]",
        "Top-1 Packet Size Dominance",
        f"{entropy_meta.get('top1_dominant_size', 0)}B ({entropy_meta.get('top1_dominance_pct', 0.0)}% dominance)",
        "[dim]PROFILED[/dim]"
    )
    ja4_meta = t2["ja4_evaluation"]
    p_ja4 = ja4_meta.get("vpn_probability", 0.50) * 100.0
    table.add_row(
        "[bold cyan]Tier 2: TLS Fingerprinting[/bold cyan]",
        "JA4 Registry Lookup",
        f"{ja4_meta.get('application_label') or 'No match'} (Prob: {p_ja4:.0f}%)",
        f"[bold {'green' if ja4_meta['system_verdict']=='VPN' else 'white'}]{ja4_meta['system_verdict']}[/]"
    )
    t2_prob_pct = t2.get("vpn_probability_pct", 50.0)
    table.add_row(
        "[bold magenta]Tier 2: Aggregate Likelihood[/bold magenta]",
        "Combined Heuristic Score",
        f"VPN Likelihood: {t2_prob_pct:.1f}% ({t2['likelihood_status']})",
        f"[bold {'green' if t2['verdict']=='VPN' else 'cyan'}]{t2['verdict']}[/]"
    )

    # InceptionTime Application Detection
    app_meta = result["application_evaluation"]
    win_agree = app_meta.get("window_agreement_percent", app_conf)
    win_cnt = app_meta.get("window_count", 0)
    app_obs = f"{app_detected} (Softmax: {app_conf:.1f}%, {win_agree:.0f}% of {win_cnt} win)"
    if app_meta.get("short_capture_warning"):
        app_obs += " [SHORT <60s PADDED]"
    table.add_row(
        "[bold yellow]Tier 3: InceptionTime DL[/bold yellow]",
        "Application Identification",
        app_obs,
        "[bold green]IDENTIFIED[/bold green]"
    )

    console.print(table)

    # -------------------------------------------------------------
    # METRIC PERFORMANCE & CONFUSION MATRIX PANEL
    # -------------------------------------------------------------
    cm_tables = []
    
    # 1. Binary VPN Classification Metrics (from InceptionTime or Tier 1/2)
    bin_eval = result.get("ml_binary_evaluation")
    bin_metrics = bin_eval.get("metrics") if bin_eval else result.get("overall_metrics")

    if bin_metrics:
        cm = bin_metrics["confusion_matrix"]
        t_cm_bin = Table(title=f"Binary VPN Detection Confusion Matrix (Acc: {bin_metrics['accuracy']}%, F1: {bin_metrics['f1_score']})", header_style="bold green")
        t_cm_bin.add_column("Actual \\ Predicted", style="bold")
        t_cm_bin.add_column("Predicted Non-VPN", justify="right")
        t_cm_bin.add_column("Predicted VPN", justify="right")
        t_cm_bin.add_row("Actual Non-VPN", f"{cm.get('TN', 0)} (TN)", f"{cm.get('FP', 0)} (FP)")
        t_cm_bin.add_row("Actual VPN", f"{cm.get('FN', 0)} (FN)", f"{cm.get('TP', 0)} (TP)")
        console.print(t_cm_bin)

    # 2. Application Classification Metrics
    app_metrics = app_meta.get("metrics")
    if app_metrics:
        cm_app = app_metrics["confusion_matrix"]
        active_cls = app_metrics["active_classes"]
        t_cm_app = Table(title=f"Application Classification Confusion Matrix (Acc: {app_metrics['accuracy']}%, F1: {app_metrics['macro_f1']})", header_style="bold yellow")
        t_cm_app.add_column("Actual \\ Predicted", style="bold")
        for c in active_cls:
            t_cm_app.add_column(c[:12], justify="right")
        for true_c in active_cls:
            row_vals = [str(cm_app.get(true_c, {}).get(pred_c, 0)) for pred_c in active_cls]
            t_cm_app.add_row(true_c, *row_vals)
        console.print(t_cm_app)

    # Narrative Panel
    narrative_text = "\n".join(result["explainability_narrative"])
    console.print(Panel(
        f"[bold white]{narrative_text}[/bold white]\n\n"
        f"[bold yellow]Final Decision Path:[/bold yellow] {exec_path}  -->  "
        f"[bold yellow]Predicted App:[/bold yellow] [bold green]{app_detected}[/bold green]",
        title="[bold green]Explainability & Attribution Summary[/bold green]",
        expand=False
    ))

    # LLM Natural Language Technical Assessment Panel
    llm_expl = result.get("llm_explanation")
    if llm_expl:
        console.print(Panel(
            f"[bold white]{llm_expl.strip()}[/bold white]",
            title="[bold cyan]Natural Language LLM Executive & Technical Assessment (SmolLM2-135M)[/bold cyan]",
            border_style="cyan",
            expand=False
        ))


def export_markdown_report(result: dict, md_path: Path):
    """Generates an exportable Markdown dossier report."""
    pcap_name = result["pcap_file"]
    flow = result["flow_metadata"]
    t1 = result["tier1_rule_based"]
    t2 = result["tier2_heuristic_based"]
    app_meta = result["application_evaluation"]
    bin_eval = result.get("ml_binary_evaluation")
    gt_vpn = result.get("ground_truth_vpn")
    gt_app = result.get("ground_truth_app")

    content = f"""# Tiered Network Traffic Classification & Explainability Report

**Analyzed Capture:** `{pcap_name}`  
**Analyzed Endpoint Flow:** `{flow['src_ip']}:{flow['src_port']} <-> {flow['dst_ip']}:{flow['dst_port']} ({flow['proto']})`  
**Total Packets Inspected:** `{flow['total_packets']}`  
**Ground Truth VPN Status:** `{gt_vpn or 'Not Specified'}`  
**Ground Truth Application:** `{gt_app or 'Not Specified'}`  

---

## 1. Executive Verdict & Decision Path

- **Final Classification:** **`{result['final_verdict']}`**
- **Identified Application:** **`{result['application_detected']}`** (Confidence: **`{result['application_confidence']}%`**)
- **Decision Engine Path:** `{result['execution_path']}`

### Explainability Narrative
"""
    for line in result["explainability_narrative"]:
        content += f"- {line}\n"

    content += f"""
---

## 2. Evaluation Metrics & Confusion Matrices

### A. Binary Detection Matrix (VPN vs Non-VPN)
"""
    bin_metrics = bin_eval.get("metrics") if bin_eval else result.get("overall_metrics")
    if bin_metrics:
        cm = bin_metrics["confusion_matrix"]
        content += f"""
- **Accuracy:** `{bin_metrics['accuracy']}%`
- **Precision:** `{bin_metrics['precision']}%`
- **Recall:** `{bin_metrics['recall']}%`
- **F1-Score:** `{bin_metrics['f1_score']}`

| Ground Truth \\ Prediction | Predicted Non-VPN | Predicted VPN |
| :--- | :---: | :---: |
| **Actual Non-VPN** | **TN: {cm.get('TN', 0)}** | **FP: {cm.get('FP', 0)}** |
| **Actual VPN** | **FN: {cm.get('FN', 0)}** | **TP: {cm.get('TP', 0)}** |
"""
    else:
        content += "\n*Ground truth not provided for binary confusion matrix calculation.*\n"

    content += """
### B. Application Identification Matrix
"""
    app_metrics = app_meta.get("metrics")
    if app_metrics:
        cm_app = app_metrics["confusion_matrix"]
        active_cls = app_metrics["active_classes"]
        content += f"""
- **Overall Accuracy:** `{app_metrics['accuracy']}%`
- **Macro F1-Score:** `{app_metrics['macro_f1']}`
- **Weighted F1-Score:** `{app_metrics['weighted_f1']}`

| Ground Truth \\ Prediction | """ + " | ".join([f"**{c}**" for c in active_cls]) + " |\n"
        content += "| :--- | " + " | ".join([":---:" for _ in active_cls]) + " |\n"
        for true_c in active_cls:
            row_str = " | ".join([str(cm_app.get(true_c, {}).get(pred_c, 0)) for pred_c in active_cls])
            content += f"| **{true_c}** | {row_str} |\n"
    else:
        content += "\n*Ground truth not provided for application confusion matrix calculation.*\n"

    content += f"""
---

## 3. Tier 1: Deterministic Rule-Based Evidence

| Parameter | Observed Evidence | Verdict / Status |
| :--- | :--- | :--- |
| **Port & Protocol** | Port `{t1['port_evaluation']['matched_port']}/{t1['port_evaluation']['transport']}` ({t1['port_evaluation']['service']}) | `{t1['port_evaluation']['verdict']}` |
| **Handshake Check** | Initial Connection Captured: `{t1['handshake_evaluation']['is_initial_connection']}` ({t1['handshake_evaluation']['handshake_type'] or 'Mid-Session'}) | `{t1['handshake_evaluation']['details']}` |
| **Opcode Fingerprint** | `{t1['opcode_evaluation']['reason']}` | `{'MATCHED' if t1['opcode_evaluation']['matched'] else 'NO_MATCH'}` |
| **ACK & MTU Analysis** | `{t1['ack_evaluation']['reason']}` / `{t1['mtu_evaluation']['reason']}` | `{'CLAMPED' if t1['mtu_evaluation']['is_clamped'] else 'NORMAL'}` |

**Tier 1 Synthesized Verdict:** **`{t1['verdict']}`**

---

## 4. Tier 2: Probabilistic & Heuristic Evidence (Non-Guarantee Indicators)

> [!NOTE]
> Handshake Gating, ACK Analyzer, and Heuristic Profiling (Entropy, Structure, JA4) provide calibrated probabilistic indicators rather than definitive guarantees. The pipeline refrains from jumping to conclusions based on these steps alone; unconfirmed cases are always evaluated by InceptionTime Deep Learning.

| Heuristic Metric | Metric Value | Calibrated Probability | Status / Interpretation |
| :--- | :--- | :---: | :--- |
| **Shannon Payload Entropy** | `{t2['entropy_evaluation']['avg_payload_entropy']} bits/byte` | `{t2['entropy_evaluation'].get('vpn_probability_pct', 50.0):.1f}%` | `{t2['entropy_evaluation']['likelihood_status']}` |
| **Top-1 Size Dominance** | `{t2['entropy_evaluation'].get('top1_dominant_size', 0)} Bytes` ({t2['entropy_evaluation'].get('top1_dominance_pct', 0.0)}%) | — | `{'CONCENTRATED' if t2['entropy_evaluation'].get('top1_dominance_pct', 0) >= 50 else 'DISPERSED'}` |
| **Handshake Gating** | Captured: `{t2['handshake_evaluation']['is_initial_connection']}` ({t2['handshake_evaluation']['handshake_type'] or 'Mid-Session'}) | `{t2['handshake_evaluation'].get('vpn_probability', 0.50)*100:.0f}%` | `{t2['handshake_evaluation']['guarantee_status']}` |
| **ACK & MTU Clamping** | `{t2['ack_evaluation']['reason']}` / `{t2['mtu_evaluation']['reason']}` | ACK: `{t2['ack_evaluation'].get('vpn_probability', 0.50)*100:.0f}%`, MTU: `{t2['mtu_evaluation'].get('vpn_probability', 0.50)*100:.0f}%` | Encapsulation heuristic (non-guarantee) |
| **JA4 TLS Signature** | `{t2['ja4_evaluation'].get('ja4_hash') or 'None'}` | `{t2['ja4_evaluation'].get('vpn_probability', 0.50)*100:.0f}%` | Registry: `{t2['ja4_evaluation'].get('application_label') or 'No Database Match'}` |
| **Aggregate Tier 2 Score** | **Combined Heuristic Likelihood** | **`{t2.get('vpn_probability_pct', 50.0):.1f}%`** | **`{t2['likelihood_status']}`** |

**Tier 2 Probabilistic Verdict:** **`{t2['verdict']}`** (Likelihood: `{t2.get('vpn_probability_pct', 50.0):.1f}%` - Non-guarantee indicator)

---

## 5. InceptionTime Deep Learning Application Inference

- **Predicted Application:** **`{app_meta.get('dominant_application', 'Unknown')}`**
- **Calibrated Softmax Confidence:** **`{app_meta.get('confidence_percent', 0.0)}%`**
- **Window Vote Agreement:** `{app_meta.get('window_agreement_percent', app_meta.get('confidence_percent', 0.0))}%` across `{app_meta.get('window_count', 0)}` sliding windows (m = 60s)
"""
    if app_meta.get("short_capture_warning"):
        content += f"- **Capture Integrity Notice:** `{app_meta['short_capture_warning']}`\n"
    if app_meta.get("top3_candidates"):
        top3_str = ", ".join([f"{c['application']} ({c['softmax_percent']}%)" for c in app_meta["top3_candidates"]])
        content += f"- **Top-3 Softmax Candidates:** {top3_str}\n"

    content += "\n### Top Table III Contributing Features (1D-CAM Attribution)\n"
    for feat in app_meta.get("top_features", []):
        content += f"- **`{feat['feature']}`**: {feat['importance_percent']}% attribution\n"

    if app_meta.get("cam_plot_path"):
        content += f"\n*CAM Heatmap Visualization saved to:* `{app_meta['cam_plot_path']}`\n"

    if result.get("llm_explanation"):
        content += f"""
---

## 6. Natural Language Technical Assessment (Local Open-Source LLM: SmolLM2-135M)

{result['llm_explanation']}
"""

    md_path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Run Tiered Traffic Classification (Rules + Heuristics + InceptionTime Deep Learning) on a PCAP.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("pcap_path", help="Path to input PCAP or PCAPNG capture file.")
    parser.add_argument("--suite", default="zenodo", choices=["zenodo", "iscx"], help="Model suite to load (default: zenodo).")
    parser.add_argument("--out", default=None, help="Output directory (default: results/tiered_eval).")
    parser.add_argument("--gt-vpn", default="auto", help="Ground truth VPN status: 'auto', 'VPN', or 'Non_VPN' (default: auto).")
    parser.add_argument("--gt-app", default="auto", help="Ground truth application name: 'auto', or app name (e.g., 'Youtube').")
    parser.add_argument("--no-llm", action="store_true", help="Disable local LLM natural language explanation generation.")

    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else ROOT_DIR / "results" / "tiered_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[*] Initializing Tiered Classifier (Rules + Heuristics + InceptionTime DL + LLM Explainer)...")
    classifier = TieredClassifier(model_suite=args.suite, enable_llm=not args.no_llm)

    print(f"[*] Processing capture: {args.pcap_path}")
    result = classifier.classify_pcap(
        args.pcap_path,
        output_dir=str(out_dir),
        model_suite=args.suite,
        ground_truth_vpn=args.gt_vpn,
        ground_truth_app=args.gt_app
    )

    # 1. Output Terminal Dashboard with Confusion Matrix
    print_terminal_dashboard(result)

    # 2. Output Structured JSON
    pcap_stem = Path(args.pcap_path).stem
    json_path = out_dir / f"verdict_{pcap_stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[+] Structured JSON Verdict exported to: {json_path}")

    # 3. Output Markdown Report
    md_path = out_dir / f"report_{pcap_stem}.md"
    export_markdown_report(result, md_path)
    print(f"[+] Markdown Dossier Report exported to: {md_path}\n")


if __name__ == "__main__":
    main()
