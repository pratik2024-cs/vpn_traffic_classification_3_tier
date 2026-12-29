# Privacy-Preserving Tiered VPN Traffic Classification & Application Identification

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-InceptionTime%20%2B%20SE--Attention-ee4c2c.svg)](https://pytorch.org/)
[![TShark + dpkt](https://img.shields.io/badge/Packet%20Ingestion-TShark%20%2B%20dpkt-007acc.svg)](https://www.wireshark.org/)
[![Tests](https://img.shields.io/badge/Suite-11%2F11%20Passing-2ea44f.svg)](tests/test_tiered_pipeline_suite.py)
[![Explainability](https://img.shields.io/badge/XAI-1D--CAM%20%2B%20SmolLM2--135M-orange.svg)]()

A privacy-preserving, **three-tier encrypted network traffic analysis framework** engineered at **CAIR, DRDO**. It detects VPN tunneling (`VPN` vs. `Non-VPN`) and identifies the underlying application (`17` Zenodo apps / `23` unified Zenodo+ISCX classes) without decrypting traffic payloads, pairing calibrated deep time-series predictions with **1D Class Activation Mapping (`1D-CAM`)** and local CPU **natural-language telemetry reports (`SmolLM2-135M-Instruct`)**.

> **Reference Research Baseline:**  
> J. Kotak, I. Yankelev, I. Bibi, Y. Elovici, and A. Shabtai, *"VPN-Encrypted Network Traffic Classification Using a Time-Series Approach"*, **IEEE Transactions on Network and Service Management (TNSM)**, Vol. 22, No. 2, pp. 2225–2242, 2025.  
> **Datasets:** Zenodo Record [13301379](https://zenodo.org/records/13301379) (`105` multi-country PCAPs) & UNB ISCX VPN-nonVPN 2016 (`11` deduplicated chronological captures).

---

## Table of Contents

1. [Architecture Overview (Three-Tier Framework)](#1-architecture-overview-three-tier-framework)
2. [End-to-End PCAP Processing Flow](#2-end-to-end-pcap-processing-flow)
3. [43-Channel Table III Time-Series & Speed-Invariant Features](#3-43-channel-table-iii-time-series--speed-invariant-features)
4. [Verified Zero-Leakage Benchmarks](#4-verified-zero-leakage-benchmarks)
5. [Repository Structure](#5-repository-structure)
6. [Prerequisites & Installation](#6-prerequisites--installation)
7. [Quickstart Usage](#7-quickstart-usage)
8. [Training, Ablation & Report Generation Scripts](#8-training-ablation--report-generation-scripts)
9. [Validation Standards & Known Limitations](#9-validation-standards--known-limitations)

---

## 1. Architecture Overview (Three-Tier Framework)

Instead of relying solely on brittle port blacklists, noisy heuristic thresholds, or leaky sliding-window splits, `TieredClassifier` (`src/pipeline/tiered_classifier.py`) enforces strict separation of responsibilities:

```mermaid
flowchart TD
    PCAP["Input Capture (.pcap / .pcapng)"] --> S1["Stage 1: Ingestion (dpkt, <=1000 pkts) + Primary Flow Metadata"]
    S1 --> T1["Tier 1 Deterministic Rules (IANA Exclusive Ports + USENIX '22 / WireGuard Opcodes)"]
    S1 --> T2["Tier 2 Probabilistic Heuristics (Handshake, P_ACK_V1/MTU, Shannon Entropy, JA4)"]
    T1 --> ROUTE{"Deterministic Rule Matched?"}
    T2 --> ROUTE
    ROUTE -- "Yes (TIER1_RULE_VPN / DUAL_TIER_VPN)" --> TS["Flow Isolation (tshark) + 43x60 Table III Windows"]
    ROUTE -- "No (ML_TIME_SERIES_EVALUATION)" --> BIN["Binary InceptionTime (VPN vs NON_VPN + Binary 1D-CAM)"]
    BIN --> TS
    TS --> APP["SE-InceptionTime 2-Model Ensemble + Softmax OOD Margin Check (< 0.15)"]
    APP --> XAI["1D-CAM Heatmap PNG + SmolLM2-135M Report + Rich / JSON / Markdown Export"]
```

| Tier | Authority | Key Modules & Mechanisms | Decision Guarantee |
| :--- | :--- | :--- | :--- |
| **Tier 1: Deterministic Rules** | **Authoritative Proof** | `PortRuleDetector` (`1194/UDP\|TCP` OpenVPN, `51820/UDP` WireGuard, `1723/TCP` PPTP, `500/4500/1701 UDP` IPsec/L2TP) & `OpcodeFingerprinter` (OpenVPN USENIX '22 Alg 1, WireGuard `0x01`/`0x02`/`0x04`). | Only exclusive port or verified opcode state-machine matches confirm `VPN` directly. Shared ports (`443/TCP`) return `AMBIGUOUS`. |
| **Tier 2: Probabilistic Heuristics** | **Non-Guarantee Score (`0.0–1.0`)** | Weighted combination of `EntropyProfiler` (`0.35`, with video-stream dispersion guard), MTU clamping `1280–1420B` (`0.20`), `JA4Fingerprinter` (`0.20` match / `0.05` miss), `HandshakeDetector` (`0.20` init / `0.05` neutral `0.50`), and `P_ACK_V1` (`0.15` / `0.05`). | Outputs calibrated likelihood only; **never** overrides Tier 1 or jumps to a verdict without ML verification. |
| **Tier 3: Deep Learning + XAI** | **ML Arbiter, App ID & Attribution** | `InceptionTime` (Binary VPN) and 2-model `InceptionTimeAttention` (`SEBlock`) probability ensemble (`App ID`), `ood_margin_threshold = 0.15`, `InceptionTimeExplainer` (`1D-CAM`), and `LLMTrafficExplainer` (`SmolLM2-135M-Instruct`). | Evaluates temporal dynamics over `(N, 43, 60)` windows and exports calibrated confidence, Top-3 candidates, OOD flags, PNG heatmaps, and reports. |

---

## 2. End-to-End PCAP Processing Flow

1. **Lead Packet Parsing (`dpkt`):** Ingests up to `1,000` packets supporting Ethernet (`DLT_EN10MB`), raw IP/TUN (`DLT_RAW=101`), and Linux cooked (`DLT_LINUX_SLL=113`) captures.
2. **Tier 1 & Tier 2 Inspection:** Evaluates L4 ports, payload opcodes, lead TCP/VPN handshakes, `P_ACK_V1`/MTU clamping, Shannon payload entropy, and JA4 fingerprints.
3. **Largest Bidirectional Flow Isolation (`tshark`):** `FlowFilterExtractor` (`src/preprocessing/flow_filter.py`) isolates the dominant 5-tuple conversation (prioritizing detected VPN ports and skipping loopback/internal IPC) into cached `*_flow.tsv` tables.
4. **Windowing & Normalization:** `Table3FeatureConstructor` (`src/features/feature_constructor.py`) constructs `60s` sliding windows (`step=1s`; captures `< 60s` are zero-padded with `short_capture_warning`) and normalizes once using **Train-only `(mean, std)`** stats.
5. **Deep Inference & OOD Check:** Averages softmax probabilities across `results/app_enhanced/app_model_ensemble*.pt`, reports Top-3 candidates, and flags `ood_detected = True` if `top1_prob - top2_prob < 0.15`.
6. **Reporting & Explainability:** Saves a `1D-CAM` plot (`app_explanation_*.png`), structured JSON verdict (`verdict_*.json`), Markdown dossier (`report_*.md`), and natural-language assessment (`SmolLM2-135M` on CPU, optional via `--no-llm`).

---

## 3. 43-Channel Table III Time-Series & Speed-Invariant Features

Packets within each 1-second bin over an `m = 60` second window yield tensor shape `(Batch, 43, 60)`:

| Channel Indices | Series | Features | Speed-Invariant Behaviour (`speed_invariant=True`) |
| :---: | :--- | :--- | :--- |
| **`0–9`** | Time Delta ($\Delta t$) | `mu_dt_*`, `std_dt_*`, `mag_dt`, `radius_dt`, `cov_dt`, `corr_dt` | Aligned across cached `.npz` and live extraction (`< 1e-3` max tensor discrepancy). |
| **`10–13, 20–21, 28–31`** | Size Ratios | `mu_sz_*`, `std_sz_*`, `mag_sz`, `radius_sz`, `cov_sz`, `corr_sz` | Directional consecutive packet-size ratio statistics. |
| **`14–19`** | Outgoing Histograms | `fw_250_pkts` .. `fw_1500_pkts` (`[0–250]`..`[1250–1500]B`) | Normalized into **per-direction fractions** (`count / n_pkts_out`). |
| **`22–27`** | Incoming Histograms | `bw_250_pkts` .. `bw_1500_pkts` (`[0–250]`..`[1250–1500]B`) | Normalized into **per-direction fractions** (`count / n_pkts_in`). |
| **`32–41`** | Cumulative Volume | `mu_cum_*`, `std_cum_*`, `mag_cum`, `radius_cum`, `cov_cum`, `corr_cum` | Cumulative upload/download byte-growth ratios. |
| **`42`** | Window Volume | `total_frame_len` | Converted to **`avg_bytes_per_pkt`** (`total_bytes / n_pkts_total`). |

*(Socket count features 44–47 from IEEE TNSM Table III are omitted because single-tunnel VPN encapsulation makes them constant `1.0`.)*

---

## 4. Verified Zero-Leakage Benchmarks

All primary results enforce **strict zero-leakage protocols**: un-normalizing pre-standardized `.npz` tensors before splitting, fitting Z-score stats on Train splits only, deduplicating identical ISCX mirror captures (`37 -> 34` unique, `11` long captures $\ge 300\text{s}$), and inserting `>= 60s` purge gaps in chronological block splits.

### A. Binary VPN vs. Non-VPN Detection

| Benchmark / Split Protocol | Test Windows | Accuracy | Macro-F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` | Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Unified Zenodo + ISCX** *(Chrono Purge-Gap)* | `1,329` | **`97.74%`** | **`0.9773`** | `[[594, 5], [25, 705]]` | [all_datasets_binary_metrics.json](results/all_datasets_binary_metrics.json) |
| **Zenodo Cross-Country** *(`Can+Eng -> Japan`)* | `4,681` | **`87.57%`** | **`0.8748`** | `[[1854, 277], [305, 2245]]` | [vpn_binary_metrics.json](results/vpn_binary_metrics.json) |
| **ISCX File / Block-Disjoint** *(Zero-Leakage)* | `501` | **`87.43%`** | **`0.8733`** | `[[241, 20], [43, 197]]` | [iscx_file_disjoint_metrics.json](results/iscx_file_disjoint_metrics.json) |
| **Cross-Dataset Zero-Shot** *(`Zenodo -> ISCX`)* | `7,177` | `66.95%` | `0.6279` | `[[3602, 740], [1632, 1203]]` | [zenodo_on_iscx_full_report.json](results/iscx/zenodo_cross_evaluation/zenodo_on_iscx_full_report.json) |
| **Real-World 14-PCAP Tiered Suite** *(Pre-Ensemble)* | `14 PCAPs` | `92.86%` | `0.9412` | `[[5, 0], [1, 8]]` | [realworld_tiered_suite.json](results/realworld_tiered_suite.json) |

### B. Cross-Country Application Identification Ablation (`Train: Canada+England` → `Unseen Test: Japan`, `17` Apps)

| Model / Training Pipeline | Japan Test | Accuracy | Macro-F1 | OvR AUC-ROC | CPU Inf. Latency | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline single `InceptionTime` (VPN-only) | `2,550` | `24.04%` | `0.2118` | `0.7278` | `3.62 ms/win` | [app_identification_metrics.json](results/app_identification_metrics.json) |
| `DANN + AdaBN` (`10` ep, Speed-Inv, VPN+NonVPN) | `4,681` | `28.75%` | `0.2829` | — | — | [dann_results.json](results/dann_training/dann_results.json) |
| `SSL Contrastive + FT` (`5+8` ep, Can+Eng only) | `4,681` | `39.84%` | `0.3490` | — | — | [ssl_results.json](results/ssl_pretrain/ssl_results.json) |
| **`SE-InceptionTime` Ensemble (`TTA=3`)** | `4,681` | **`46.36%`** | **`0.3887`** *(W:`0.4094`)* | **`0.8465`** | `7.44 ms/win` | [ensemble_results.json](results/app_enhanced/ensemble_results.json) |
| **`SE-InceptionTime` Ensemble (No-TTA Live)** | `4,681` | **`46.61%`** | `0.3848` | **`0.8465`** *(W:`0.8478`)* | `7.44 ms/win` | `app_model_ensemble.pt` |

### C. Unified 23-Class, ISCX & Within-Country Application Results

| Evaluation Scope | Classes | Test Samples | Accuracy | Macro-F1 | Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Unified `Zenodo + ISCX`** *(Chrono Purge-Gap)* | `23` | `1,329` | **`83.97%`** | **`0.8306`** | [all_datasets_app_metrics.json](results/all_datasets_app_metrics.json) |
| **ISCX File / Block-Disjoint** *(Zero-Leakage VPN)* | `4` | `240` | **`93.33%`** | **`0.9343`** | [iscx_file_disjoint_metrics.json](results/iscx_file_disjoint_metrics.json) |
| **Within-Country Temporal Holdout** (`Canada / England / Japan`) | `17` | `510 / 510 / 501` | `93.33% / 93.53% / 94.61%` | `0.9328 / 0.9349 / 0.9469` | `results/country_models/` |
| **Zenodo Category ID Cross-Country** *(`Can+Eng -> Japan`)* | `4` | `2,550` | `21.10%` | `0.1939` | [category_classification_metrics.json](results/category_classification_metrics.json) |

*(Legacy checkpoints in `results/iscx/app_detection/iscx_app_metrics.json` (`99.65%`) and `results/iscx/binary/iscx_binary_metrics.json` (`95.26%`) used `1s`-sliding-window splits prior to purge-gap deduplication; prefer the zero-leakage chronological/unified numbers above.)*

---

## 5. Repository Structure

```text
vpn_traffic_classification/
├── README.md
├── README_RULE_HEURISTIC_PIPELINE.md         # Detailed Three-Tier Rules + Heuristics spec
├── PROJECT_INITIATION_DOCUMENT.md
├── COMPLETE_BEGINNER_GUIDE.md
│
├── src/
│   ├── data/
│   │   ├── flow_extractor.py                 # Legacy 4-channel packet sequence builder
│   │   └── pcap_inspector.py                 # Dataset scanner & category mapping
│   ├── preprocessing/
│   │   └── flow_filter.py                    # TShark single-largest bidirectional flow isolator
│   ├── features/
│   │   └── feature_constructor.py            # 43-channel Table III + speed_invariant & tensor transforms
│   ├── rules/
│   │   ├── port_detector.py                  # Exclusive IANA VPN ports vs shared 443/TCP
│   │   ├── handshake_detector.py             # TCP SYN / OpenVPN Reset / WireGuard Init gating
│   │   ├── opcode_fingerprinter.py           # USENIX '22 Algorithm 1 + WireGuard/IPsec/PPTP checks
│   │   └── ack_analyzer.py                   # OpenVPN P_ACK_V1 & MTU clamping probabilities
│   ├── heuristics/
│   │   ├── entropy_profiler.py               # Shannon entropy + size dominance + video guard
│   │   └── ja4_fingerprinter.py              # JA4 TLS allowlist / blocklist matcher
│   ├── models/
│   │   └── inception_time.py                 # InceptionTime, SEBlock, InceptionTimeAttention, build_inception_model
│   ├── explainability/
│   │   ├── cam_explainer.py                  # Gradient 1D-CAM plots & 43-channel attribution
│   │   └── llm_explainer.py                  # Local SmolLM2-135M narrative generator (+ fallback)
│   └── pipeline/
│       └── tiered_classifier.py              # End-to-end 3-tier orchestrator & OOD margin guard
│
├── scripts/
│   ├── evaluate_tiered_pcap.py               # Primary single-PCAP CLI evaluator (Rich/JSON/MD/PNG)
│   ├── print_all_metrics_terminal.py         # Prints all verified metric & confusion matrices
│   ├── train_app_enhanced.py                 # SE-InceptionTime ensemble + Focal + Mixup + TTA trainer
│   ├── domain_adversarial_train.py           # GRL Domain-Adversarial + AdaBN cross-country trainer
│   ├── self_supervised_pretrain.py           # Contrastive SSL pre-training (Canada+England only)
│   ├── evaluate_all_datasets_binary.py       # Unified Zenodo+ISCX binary VPN chronological benchmark
│   ├── evaluate_all_datasets_app.py          # Unified Zenodo+ISCX 23-class chronological benchmark
│   ├── evaluate_realistic_benchmarks.py      # Zero-leakage block-disjoint + 14-PCAP suite runner
│   ├── train_iscx_pipeline.py                # Separate ISCX extraction & training pipeline
│   └── generate_cair_final_report.py         # Builds 11-chapter CAIR-DRDO Word (.docx) report
│
├── tests/
│   └── test_tiered_pipeline_suite.py         # 11-test unit + end-to-end PCAP verification suite
│
├── data/
│   ├── signatures/                           # JA4 CSV registries (clean_browsers.csv, vpn_and_bots.csv)
│   └── processed/table3_dataset_m60.npz      # Cached Zenodo (14985, 43, 60) dataset
│
└── results/
    ├── dataset_manifest.csv                  # 105-PCAP Zenodo audit manifest
    ├── app_enhanced/                         # SE-InceptionTime 2-model ensemble & ensemble_results.json
    ├── dann_training/                        # DANN + AdaBN checkpoint & metrics
    ├── ssl_pretrain/                         # Contrastive SSL weights & fine-tune metrics
    ├── tiered_eval/                          # CLI JSON verdicts, Markdown dossiers & 1D-CAM PNGs
    └── *metrics.json / *.pt                  # Verified benchmark reports & checkpoints
```

---

## 6. Prerequisites & Installation

### System Requirements
* **OS:** Windows 10/11, Ubuntu 20.04+, or macOS
* **Python:** `3.10`, `3.11`, or `3.12`
* **Wireshark `tshark` CLI** on system `PATH`:
  * *Windows:* Install Wireshark (with `TShark` CLI) and verify `tshark --version`
  * *Ubuntu/Linux:* `sudo apt-get update && sudo apt-get install -y tshark`

### Environment Setup
```powershell
git clone <YOUR_REPO_URL>
cd vpn_traffic_classification

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy pandas scikit-learn scipy dpkt matplotlib rich transformers python-docx scapy
```

On headless Linux / multi-core CPU servers, export before running:
```bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MPLBACKEND=Agg
```

---

## 7. Quickstart Usage

### 1. Run the Automated Unit & PCAP Integration Suite (`11/11`)
```powershell
python tests/test_tiered_pipeline_suite.py
```

### 2. Classify Any PCAP / PCAPNG End-to-End
```powershell
# Full Three-Tier Pipeline + 1D-CAM + SmolLM2-135M Executive Report
python scripts/evaluate_tiered_pcap.py "path\to\capture.pcapng" --out results/run_check

# Fast offline/headless mode (deterministic explanation only, skips loading LLM weights)
python scripts/evaluate_tiered_pcap.py "path\to\capture.pcapng" --no-llm --out results/run_check

# Evaluate with explicit ground-truth labels (computes Accuracy, F1, and Confusion Matrix)
python scripts/evaluate_tiered_pcap.py "path\to\capture.pcapng" --gt-vpn VPN --gt-app Youtube --out results/run_check
```
Outputs are saved into `results/run_check/`: `verdict_<stem>.json`, `report_<stem>.md`, and `app_explanation_<stem>.png`.

### 3. View All Benchmark Tables & Confusion Matrices in Terminal
```powershell
python scripts/print_all_metrics_terminal.py
# Or instant cached view without live AUC/latency pass:
python scripts/print_all_metrics_terminal.py --skip-live-timing
```

---

## 8. Training, Ablation & Report Generation Scripts

```powershell
# Train enhanced SE-InceptionTime ensemble (zero-leakage, Train-only stats, speed-invariant, TTA)
python scripts/train_app_enhanced.py --include-nonvpn --speed-invariant --use-attention --num-blocks 2 --num-models 2 --epochs 12 --batch-size 256 --tta

# Run Domain-Adversarial Training + AdaBN (Canada+England -> Unseen Japan)
python scripts/domain_adversarial_train.py --include-nonvpn --speed-invariant --num-blocks 2 --epochs 10 --batch-size 256

# Run Self-Supervised Contrastive Pre-training (Canada+England only) + Fine-Tuning
python scripts/self_supervised_pretrain.py --include-nonvpn --speed-invariant --ssl-epochs 5 --ft-epochs 8 --num-blocks 2 --batch-size 256

# Run Unified Zenodo + ISCX chronological purge-gap benchmarks
python scripts/evaluate_all_datasets_binary.py
python scripts/evaluate_all_datasets_app.py

# Generate formal 11-chapter CAIR-DRDO Word (.docx) final report
python scripts/generate_cair_final_report.py --author "Your Name" --roll "ID" --degree "B.Tech CS" --college "Your College" --guide "Guide Name, Sc 'C'"
```

---

## 9. Validation Standards & Known Limitations

* **Binary Checkpoint Fallback Scope:** `TieredClassifier` uses `results/app_enhanced/app_model_ensemble.pt` for Application ID, while Binary ML fallback currently loads [inceptiontime_binary_vpn_model.pt](results/inceptiontime_binary_vpn_model.pt) (Zenodo-only) until the `97.74%` unified Zenodo+ISCX binary model is exported into `results/app_enhanced/`.
* **Short Captures & Offloading:** Flows `< 60s` zero-pad trailing bins (`short_capture_warning` + lower `softmax_margin`), and NIC TSO/LRO jumbo packets (`> 1500B`) distort histogram bins if hardware offloading is enabled during capture.
* **Large-PCAP Throughput:** `FlowFilterExtractor` currently sums flow bytes with `df.iterrows()`, and `TieredClassifier` runs unbatched window inference; for multi-hour captures, vectorize flow aggregation or pass higher `slide_step` strides in benchmark scripts.
* **Cross-Country Domain Gap:** While `SE-InceptionTime` nearly doubled unseen Japan accuracy (`24.04% -> 46.61%`, `0.8465` OvR AUC-ROC), sparse messaging apps remain sensitive to cross-ISP jitter compared to same-region flows (`93%–94%`).

