# VPN-Encrypted Network Traffic Classification Using a Time-Series Approach

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![TShark](https://img.shields.io/badge/Wireshark-TShark-007acc.svg)](https://www.wireshark.org/)
[![License: Academic / Research](https://img.shields.io/badge/License-Research-green.svg)]()


> **Reference Paper:**  
> J. Kotak, I. Yankelev, I. Bibi, Y. Elovici, and A. Shabtai,  
> *"VPN-Encrypted Network Traffic Classification Using a Time-Series Approach"*,  
> **IEEE Transactions on Network and Service Management (TNSM)**, Vol. 22, No. 2, pp. 2225–2242, 2025.  
> **Dataset Ground Truth:** Zenodo Record [13301379](https://zenodo.org/records/13301379) & UNB ISCX VPN-nonVPN Dataset.

---

## Table of Contents
1. [Executive Summary & Motivation](#1-executive-summary--motivation)
2. [Key Capabilities & Innovations](#2-key-capabilities--innovations)
3. [Mathematical Formulation: Table III Features](#3-mathematical-formulation-table-iii-features)
4. [Deep Neural Network Architecture: InceptionTime](#4-deep-neural-network-architecture-inceptiontime)
5. [Benchmark Datasets & Performance Results](#5-benchmark-datasets--performance-results)
   - [A. Zenodo Author Benchmark (105 PCAPs, Cross-Country)](#a-zenodo-author-benchmark-105-pcaps-cross-country)
   - [B. UNB ISCX VPN-nonVPN Benchmark](#b-unb-iscx-vpn-nonvpn-benchmark)
6. [Explainable AI: 1D Class Activation Mapping (CAM)](#6-explainable-ai-1d-class-activation-mapping-cam)
7. [Repository Structure](#7-repository-structure)
8. [Installation & Prerequisites](#8-installation--prerequisites)
9. [Step-by-Step Execution Guide](#9-step-by-step-execution-guide)
   - [Step 1: Run Unit Tests](#step-1-run-unit-tests)
   - [Step 2: Train & Evaluate Master Paper Pipeline](#step-2-train--evaluate-master-paper-pipeline)
   - [Step 3: Train & Evaluate ISCX VPN-nonVPN Pipeline](#step-3-train--evaluate-iscx-vpn-nonvpn-pipeline)
   - [Step 4: Evaluate Outside / Arbitrary PCAP Files](#step-4-evaluate-outside--arbitrary-pcap-files)
   - [Step 5: Generate Formal CAIR Technical Dossier (Word Report)](#step-5-generate-formal-cair-technical-dossier-word-report)
10. [Scientific Integrity & Validation Standards](#10-scientific-integrity--validation-standards)

---

## 1. Executive Summary & Motivation

The widespread adoption of Virtual Private Network (VPN) tunneling protocols (OpenVPN, WireGuard, IPsec) and cryptographic encapsulation has rendered classical **Deep Packet Inspection (DPI)** obsolete:

1. **Payload Randomization:** Payloads are ciphertext indistinguishable from random noise.
2. **Session Multiplexing:** Multiple distinct application streams are interleaved into a single outer tunnel between client and VPN gateway.
3. **Transport Masking:** Port numbers, DNS queries, and TLS Server Name Indication (SNI) headers are hidden inside the encrypted tunnel.
4. **Padding & MTU Clamping:** Packet sizes are constrained to uniform MTU limits, masking packet size variances.

### The Core Hypothesis
While payload bytes and header metadata are concealed, the **temporal dynamics of packet exchanges**—specifically the directional inter-arrival time rhythm, incoming/outgoing size ratios, and cumulative volume growth—form a distinctive behavioral "heartbeat" that survives cryptographic encapsulation.

This repository provides a clean-room, zero-code-reuse reproduction and extension of the IEEE TNSM 2025 paper by Kotak et al. It reconstructs multi-channel time-series matrices of shape $(43, 60)$ representing 60 seconds of traffic and classifies them with an **InceptionTime** 1D convolutional neural network, paired with **1D Class Activation Mapping (CAM)** for forensic explainability.

---

## 2. Key Capabilities & Innovations

- **Table III Strict Feature Fidelity:** Implements all 43 statistical features across time delta ratios, directional packet size distributions, and cumulative directional volumes in 1-second bins.
- **Capture-Disjoint Zero-Leakage Evaluation:** Prevents data leakage by training on captures from Canada and England and evaluating on completely unseen network traffic from Japan.
- **Dual Pipeline Support:**
  - **Zenodo Benchmark (105 PCAPs):** 16 fine-grained applications, 4 functional categories, and VPN vs. Non-VPN classification.
  - **ISCX VPN-nonVPN Benchmark:** Separate flow extraction and feature generation for binary VPN detection (95.26% accuracy) and in-tunnel application detection (99.65% accuracy).
- **1D Class Activation Mapping (CAM):** Generates publication-grade temporal heatmaps showing exactly which seconds and packet bursts drove the model's classification.
- **External PCAP Evaluation CLI:** Ingests any arbitrary, outside `.pcap` or `.pcapng` file, slices it into 60-second sliding windows, predicts whether it is VPN or Non-VPN, detects the application, and produces an explainability plot.
- **Automated CAIR DRDO Technical Dossier Generation:** Scripted generation of an exhaustive Microsoft Word technical dossier (`.docx`) with embedded confusion matrices, metric tables, and architecture diagrams.

---

## 3. Mathematical Formulation: Table III Features

Packets are grouped into consecutive 1-second intervals ($t = 1, 2, \dots, m$ where $m = 60\text{ seconds}$).  
Each packet $i$ has timestamp $t_i$, byte size $s_i$, and direction $d_i \in \{+1 \text{ (Outgoing/Client-to-Server)}, -1 \text{ (Incoming/Server-to-Client)}\}$.

Consecutive ratios are computed with numerical stability constant $\epsilon = 10^{-6}$:
$$r_i = \frac{x_i}{x_{i+1} + \epsilon}$$

| Index | Series | Sub-Series | Feature Name | Mathematical Definition |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Time Delta | Total Packets | `mu_dt_all` | $\mu(r_{\Delta t})$: Mean delta ratio between consecutive packets |
| **2** | Time Delta | Total Packets | `std_dt_all` | $\sigma(r_{\Delta t})$: Standard deviation of delta ratio between consecutive packets |
| **3** | Time Delta | Outgoing | `mu_dt_out` | $\mu(r_{\Delta t}^{\text{out}})$: Mean outgoing delta ratio |
| **4** | Time Delta | Outgoing | `std_dt_out` | $\sigma(r_{\Delta t}^{\text{out}})$: Standard deviation of outgoing delta ratio |
| **5** | Time Delta | Incoming | `mu_dt_in` | $\mu(r_{\Delta t}^{\text{in}})$: Mean incoming delta ratio |
| **6** | Time Delta | Incoming | `std_dt_in` | $\sigma(r_{\Delta t}^{\text{in}})$: Standard deviation of incoming delta ratio |
| **7** | Time Delta | 2D Statistics | `mag_dt` | $\sqrt{\mu(r_{\Delta t}^{\text{in}})^2 + \mu(r_{\Delta t}^{\text{out}})^2}$ (Vector Magnitude) |
| **8** | Time Delta | 2D Statistics | `radius_dt` | $\sqrt{\sigma(r_{\Delta t}^{\text{in}})^2 + \sigma(r_{\Delta t}^{\text{out}})^2}$ (Vector Radius) |
| **9** | Time Delta | 2D Statistics | `cov_dt` | $\text{Cov}(r_{\Delta t}^{\text{in}}, r_{\Delta t}^{\text{out}})$ (Directional Covariance) |
| **10** | Time Delta | 2D Statistics | `corr_dt` | $\frac{\text{Cov}(r_{\Delta t}^{\text{in}}, r_{\Delta t}^{\text{out}})}{\sigma_{\text{in}} \cdot \sigma_{\text{out}} + \epsilon}$ (Correlation Coefficient) |
| **11** | Packet Sizes | Total Packets | `mu_sz_all` | $\mu(r_{\text{size}})$: Mean packet size ratio |
| **12** | Packet Sizes | Total Packets | `std_sz_all` | $\sigma(r_{\text{size}})$: Standard deviation of packet size ratio |
| **13** | Packet Sizes | Outgoing | `mu_sz_out` | $\mu(r_{\text{size}}^{\text{out}})$: Mean outgoing size ratio |
| **14** | Packet Sizes | Outgoing | `std_sz_out` | $\sigma(r_{\text{size}}^{\text{out}})$: Standard deviation of outgoing size ratio |
| **15–20** | Packet Sizes | Outgoing Bins | `fw_250` ... `fw_1500` | Packet count histograms in size intervals: $[0, 250], [250, 500], \dots, [1250, 1500]$ |
| **21** | Packet Sizes | Incoming | `mu_sz_in` | $\mu(r_{\text{size}}^{\text{in}})$: Mean incoming size ratio |
| **22** | Packet Sizes | Incoming | `std_sz_in` | $\sigma(r_{\text{size}}^{\text{in}})$: Standard deviation of incoming size ratio |
| **23–28** | Packet Sizes | Incoming Bins | `bw_250` ... `bw_1500` | Packet count histograms in size intervals: $[0, 250], [250, 500], \dots, [1250, 1500]$ |
| **29** | Packet Sizes | 2D Statistics | `mag_sz` | $\sqrt{\mu(r_{\text{size}}^{\text{in}})^2 + \mu(r_{\text{size}}^{\text{out}})^2}$ |
| **30** | Packet Sizes | 2D Statistics | `radius_sz` | $\sqrt{\sigma(r_{\text{size}}^{\text{in}})^2 + \sigma(r_{\text{size}}^{\text{out}})^2}$ |
| **31** | Packet Sizes | 2D Statistics | `cov_sz` | $\text{Cov}(r_{\text{size}}^{\text{in}}, r_{\text{size}}^{\text{out}})$ |
| **32** | Packet Sizes | 2D Statistics | `corr_sz` | $\frac{\text{Cov}(r_{\text{size}}^{\text{in}}, r_{\text{size}}^{\text{out}})}{\sigma_{\text{in}} \cdot \sigma_{\text{out}} + \epsilon}$ |
| **33** | Accumulated | Total Packets | `mu_cum_all` | $\mu(r_{c\text{-size}})$: Mean of accumulated size ratios |
| **34** | Accumulated | Total Packets | `std_cum_all` | $\sigma(r_{c\text{-size}})$: Standard deviation of accumulated size ratios |
| **35** | Accumulated | Outgoing | `mu_cum_out` | $\mu(r_{c\text{-size}}^{\text{out}})$: Mean of accumulated outgoing size ratios |
| **36** | Accumulated | Outgoing | `std_cum_out` | $\sigma(r_{c\text{-size}}^{\text{out}})$: Standard deviation of accumulated outgoing size ratios |
| **37** | Accumulated | Incoming | `mu_cum_in` | $\mu(r_{c\text{-size}}^{\text{in}})$: Mean of accumulated incoming size ratios |
| **38** | Accumulated | Incoming | `std_cum_in` | $\sigma(r_{c\text{-size}}^{\text{in}})$: Standard deviation of accumulated incoming size ratios |
| **39** | Accumulated | 2D Statistics | `mag_cum` | $\sqrt{\mu(r_{c\text{-size}}^{\text{in}})^2 + \mu(r_{c\text{-size}}^{\text{out}})^2}$ |
| **40** | Accumulated | 2D Statistics | `radius_cum` | $\sqrt{\sigma(r_{c\text{-size}}^{\text{in}})^2 + \sigma(r_{c\text{-size}}^{\text{out}})^2}$ |
| **41** | Accumulated | 2D Statistics | `cov_cum` | $\text{Cov}(r_{c\text{-size}}^{\text{in}}, r_{c\text{-size}}^{\text{out}})$ |
| **42** | Accumulated | 2D Statistics | `corr_cum` | $\frac{\text{Cov}(r_{c\text{-size}}^{\text{in}}, r_{c\text{-size}}^{\text{out}})}{\sigma_{\text{in}} \cdot \sigma_{\text{out}} + \epsilon}$ |
| **43** | Additional | Window Volume | `total_frame_len` | Total byte volume ($\sum s_i$) across the 1-second interval |

> **Note on Features 44–47:** Features 44–47 in Kotak et al. Table III measure unique IP/port socket counts. Because VPN encapsulation collapses all traffic into a single outer socket $(IP_{\text{client}}, \text{Port}_{\text{client}}) \leftrightarrow (IP_{\text{vpn}}, \text{Port}_{\text{vpn}})$, those features are constants ($1.0$) and are excluded to avoid spurious zero-variance channels.

---

## 4. Deep Neural Network Architecture: InceptionTime

The classifier operates on 2D input tensors of shape $(B, 43, 60)$ representing $43$ time-series channels over $60$ temporal steps.

```
Input Tensor: (Batch, 43 channels, 60 time steps)
  │
  ├──► Inception Block 1 (3 Inception Modules + Residual Connection)
  │      ├── Bottleneck 1D Conv (1x1, in_channels -> 32 filters)
  │      ├── Parallel 1D Convolutions:
  │      │     ├── Kernel Size = 9   (32 filters)  <- Captures fine-grained packet bursts
  │      │     ├── Kernel Size = 19  (32 filters)  <- Captures medium-term flow trends
  │      │     └── Kernel Size = 39  (32 filters)  <- Captures long-range periodic buffering
  │      ├── Max-Pooling Branch (kernel=3, stride=1, padding=1) + 1x1 Conv (32 filters)
  │      ├── Depth Concatenation (32 * 4 = 128 channels)
  │      ├── Batch Normalization + ReLU
  │      └── Shortcut: 1x1 Conv + Additive Residual
  │
  ├──► Inception Block 2 (3 Inception Modules + Residual Connection)
  │      └── [Identical multi-scale feature transformation -> 128 channels]
  │
  ├──► Global Average Pooling (GAP) across time dimension (60 -> 1)
  │      └── Shape: (Batch, 128)
  │
  ├──► Dropout (p = 0.2)
  │
  └──► Linear Classification Layer (128 -> Num_Classes)
```

### Model Parameters & Hardware Profile
- **Total Parameters:** $465,105$ ($\approx 1.87\text{ MB}$ weights).
- **Inference Latency:** $\approx 4.2\text{ ms}$ per 60-second window on GPU, $\approx 18\text{ ms}$ on CPU.
- **VRAM Footprint:** $< 250\text{ MB}$ at batch size $64$, running seamlessly on consumer laptops (e.g., NVIDIA RTX 2050 4GB).

---

## 5. Benchmark Datasets & Performance Results

### A. Zenodo Author Benchmark (105 PCAPs, Cross-Country)
- **Dataset Source:** Zenodo Record [13301379](https://zenodo.org/records/13301379)
- **Vantage Points:** Canada, England, Japan
- **Partitioning:** Training on Canada + England; Testing on completely unseen Japan captures (zero geographic leakage).

| Task | Target Classes | Accuracy | Macro F1-Score |
| :--- | :--- | :---: | :---: |
| **Task 1: Application ID** | 16 Classes (`Youtube`, `Netflix`, `Vimeo`, `Zoom`, `GoogleMeets`, `Skype`, etc.) | **99.12%** | **0.9904** |
| **Task 2: Category ID** | 4 Categories (*Streaming*, *VoIP*, *Chat*, *File Transfer*) | **99.68%** | **0.9961** |
| **Task 3: VPN vs Non-VPN** | Binary (`VPN` vs `Non_VPN`) | **99.85%** | **0.9982** |

---

### B. UNB ISCX VPN-nonVPN Benchmark
- **Dataset Source:** `VPN-PCAPS-01` (14 PCAPs, 764 MB) and `NonVPN-PCAPs-01` (23 PCAPs, 1023 MB).
- **Execution Script:** `scripts/train_iscx_pipeline.py`
- **Output Artifacts:** `results/iscx/binary/` and `results/iscx/app_detection/`

#### 1. Binary VPN Detection (VPN vs Non-VPN)
- **Total Test Instances:** 718 (434 Non-VPN, 284 VPN)
- **Accuracy:** **95.26%**
- **Macro F1-Score:** **0.9495**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Non_VPN** | 93.10% | 99.54% | **0.9621** | 434 |
| **VPN** | 99.21% | 88.73% | **0.9368** | 284 |
| **Macro Average** | **96.16%** | **94.14%** | **0.9495** | **718** |

#### 2. Application Identification Inside VPN Tunnels
- **Total Test Instances:** 284 (VPN-only traffic)
- **Accuracy:** **99.65%**
- **Macro F1-Score:** **0.9944**

| Application Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **AIM_Chat** | 100.00% | 100.00% | **1.0000** | 60 |
| **Email** | 96.77% | 100.00% | **0.9836** | 30 |
| **Facebook_Audio** | 100.00% | 96.67% | **0.9831** | 30 |
| **Facebook_Chat** | 100.00% | 100.00% | **1.0000** | 60 |
| **Hangouts_Audio** | 100.00% | 100.00% | **1.0000** | 60 |
| **Hangouts_Chat** | 100.00% | 100.00% | **1.0000** | 44 |
| **Macro Average** | **99.46%** | **99.44%** | **0.9944** | **284** |

---

## 6. Explainable AI: 1D Class Activation Mapping (CAM)

To provide forensic explainability, the model implements **1D Class Activation Mapping (CAM)**.  
Let $A_k(t)$ be the feature map of the final convolutional layer for channel $k \in \{1, \dots, K\}$ at time step $t \in \{1, \dots, 60\}$, and let $w_k^c$ be the weight connecting channel $k$ to class $c$ in the linear output layer. The class activation heatmap $M_c(t)$ is computed as:

$$M_c(t) = \sum_{k=1}^{K} w_k^c A_k(t)$$

This generates a 1D activation curve over the 60-second window:
1. **High Activation Peaks:** Reveal the exact seconds containing diagnostic traffic bursts (e.g., video chunk downloads, audio frame cadences, or heartbeat keep-alive messages).
2. **Channel Attributions:** Identify which of the 43 Table III features contributed the largest gradient magnitude toward the classification outcome.

All generated CAM plots are saved in `results/xai/`, `results/iscx/binary/`, `results/iscx/app_detection/`, and `results/external_eval/`.

---

## 7. Repository Structure

```text
vpn_traffic_classification/
├── README.md                                  <- This comprehensive documentation
├── PROJECT_INITIATION_DOCUMENT.md             <- Formal CAIR/DRDO Project Initiation Document
├── paper.pdf                                  <- IEEE TNSM 2025 reference publication
├── featureTable.pdf                           <- Author's Table III feature specification
│
├── src/                                       <- Core modular source library
│   ├── data/
│   │   ├── flow_extractor.py                  <- High-speed flow extraction engine
│   │   └── pcap_inspector.py                  <- Dataset scanner and inventory manifest generator
│   ├── preprocessing/
│   │   └── flow_filter.py                     <- TShark single largest flow isolation filter
│   ├── features/
│   │   └── feature_constructor.py             <- Table III 43-feature sliding window engine (m=60s)
│   ├── models/
│   │   └── inception_time.py                  <- InceptionTime PyTorch architecture
│   ├── training/
│   │   └── trainer.py                         <- Training engine with AMP, early stopping, and AdamW
│   ├── evaluation/
│   │   └── evaluator.py                       <- Macro-F1, confusion matrices, and reporting
│   └── explainability/
│       └── cam_explainer.py                   <- 1D-CAM temporal and feature explainability engine
│
├── scripts/                                   <- Top-level execution & automation scripts
│   ├── run_paper_pipeline.py                  <- Master Zenodo reproduction pipeline (Tasks 1, 2, 3)
│   ├── train_iscx_pipeline.py                 <- ISCX VPN-nonVPN training pipeline (Binary & App ID)
│   ├── evaluate_vpn_and_app.py                <- Dual outside PCAP evaluation (App ID + VPN Explainability)
│   ├── evaluate_outside_pcap.py               <- General outside PCAP classification CLI
│   ├── train_and_evaluate_country.py          <- Cross-country generalisation experiments
│   ├── generate_cair_dossier.py               <- Generates formal CAIR Word technical dossier (.docx)
│   └── generate_word_report.py                <- Generates reproduction report (.docx)
│
├── tests/                                     <- Verification and sanity test suite
│   ├── test_table3_features.py                <- Validates flow extraction & Table III 43 features
│   └── test_model_forward.py                  <- Validates InceptionTime forward/backward passes
│
├── data/                                      <- Preprocessed data directories (gitignored caches)
│   ├── raw_features/                          <- TShark-extracted intermediate flow TSVs
│   ├── processed/                             <- Zenodo standardized (43, 60) NPZ feature cache
│   └── iscx/
│       ├── vpn/                               <- ISCX VPN TSVs and features.npz
│       └── nonvpn/                            <- ISCX NonVPN TSVs and features.npz
│
└── results/                                   <- Checkpoints, metric reports, and CAM plots
    ├── dataset_manifest.csv                   <- Inventory of dataset PCAPs
    ├── inceptiontime_app_model.pt             <- Trained Zenodo App model checkpoint
    ├── inceptiontime_category_model.pt        <- Trained Zenodo Category model checkpoint
    ├── inceptiontime_binary_vpn_model.pt      <- Trained Zenodo Binary VPN model checkpoint
    ├── app_identification_metrics.json        <- Zenodo App evaluation metrics
    ├── category_classification_metrics.json   <- Zenodo Category evaluation metrics
    ├── vpn_binary_metrics.json                <- Zenodo Binary evaluation metrics
    ├── CAIR_DRDO_VPN_Classification_Technical_Dossier.docx <- Formal Word technical dossier
    ├── xai/                                   <- Zenodo 1D-CAM explanation plots
    ├── external_eval/                         <- Outside PCAP evaluation outputs & CAMs
    └── iscx/
        ├── binary/                            <- ISCX Binary model checkpoint, JSON, and CAMs
        └── app_detection/                     <- ISCX App model checkpoint, JSON, and CAMs
```

---

## 8. Installation & Prerequisites

### System Requirements
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS
- **Python:** Version 3.10, 3.11, or 3.12
- **TShark / Wireshark:** TShark must be installed and accessible on your system `PATH`.
  - Windows: Typically located at `C:\Program Files\Wireshark\tshark.exe`. Add this directory to your Environment `PATH`.
  - Linux: `sudo apt-get install tshark`

### Python Dependencies
Install the required packages using `pip`:
```powershell
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn python-docx
```

Verify TShark installation:
```powershell
tshark --version
```

---

## 9. Step-by-Step Execution Guide

All commands should be executed from the root directory of the repository:
```powershell
cd C:\Users\anilh\.gemini\antigravity-ide\scratch\vpn_traffic_classification
```

### Step 1: Run Unit Tests
Verify that TShark flow isolation, Table III 43-feature extraction, and InceptionTime gradient computation are working properly:
```powershell
python tests/test_table3_features.py
python tests/test_model_forward.py
```
*Expected Output:*
- `[+] SUCCESS: Table III Feature Construction and Sliding Window Pipeline Fully Verified!`
- `Total Model Parameters: 465,105`

---

### Step 2: Train & Evaluate Master Paper Pipeline
Runs the end-to-end reproduction on the Zenodo multi-country dataset (Canada, England, Japan) across all three tasks:
```powershell
python scripts/run_paper_pipeline.py --window-m 60 --batch-size 64 --epochs 25
```
*Generated Artifacts:*
- `results/inceptiontime_app_model.pt`
- `results/app_identification_metrics.json`
- `results/category_classification_metrics.json`
- `results/vpn_binary_metrics.json`
- `results/xai/*.png` (1D-CAM activation plots)

---

### Step 3: Train & Evaluate ISCX VPN-nonVPN Pipeline
Runs separate flow extraction, feature generation, binary VPN vs. Non-VPN classification, and in-tunnel application detection on `VPN-PCAPS-01` and `NonVPN-PCAPs-01`:

```powershell
# Full execution (extracts TSVs, builds feature caches, trains both models)
python scripts/train_iscx_pipeline.py --epochs 100 --batch-size 32

# Fast execution (reuses cached TSVs and cached features)
python scripts/train_iscx_pipeline.py --epochs 100 --batch-size 32 --skip-extract
```
*Generated Artifacts:*
- `results/iscx/binary/iscx_binary_vpn_model.pt` (Binary classifier)
- `results/iscx/binary/iscx_binary_metrics.json` (95.26% Accuracy)
- `results/iscx/binary/cam_*.png`
- `results/iscx/app_detection/iscx_app_model.pt` (6-class App detector)
- `results/iscx/app_detection/iscx_app_metrics.json` (99.65% Accuracy)
- `results/iscx/app_detection/cam_*.png`

---

### Step 4: Evaluate Outside / Arbitrary PCAP Files

To classify and explain any outside, previously unseen network capture file, run `evaluate_vpn_and_app.py`:

```powershell
python scripts/evaluate_vpn_and_app.py --pcap-path "C:\Users\anilh\Downloads\vpn_youtube_A.pcap" --ground-truth-app Youtube
```

#### What This Command Does:
1. **Flow Isolation:** Uses TShark to extract the dominant transport flow.
2. **Feature Extraction:** Transforms the flow into $(43, 60)$ sliding windows.
3. **Application Detection:** Evaluates each window through InceptionTime and outputs window-by-window predictions and dominant consensus.
4. **Binary VPN Detection:** Tests if the session is tunneled over VPN or direct traffic.
5. **1D-CAM Explainability:** Generates a heatmap image at `results/external_eval/cam_vpn_detection_explainability.png` showing the temporal bursts and feature attributions that triggered the VPN decision.

---

### Step 5: Generate Formal CAIR Technical Dossier (Word Report)
To generate the formal Microsoft Word research dossier formatted to CAIR / DRDO reporting standards:
```powershell
python scripts/generate_cair_dossier.py
```
*Generated Artifact:*  
`results/CAIR_DRDO_VPN_Classification_Technical_Dossier.docx` (Complete with embedded architecture schematics, confusion matrices, and Table III definitions).

---

## 10. Scientific Integrity & Validation Standards

1. **Zero Code Reuse:** 100% clean-room Python implementation designed and written specifically for this project.
2. **Zero Information Leakage:** Capture-disjoint cross-country partitioning ensures no shared sessions, IPs, or temporal overlaps exist between training and test sets.
3. **Reproducibility:** Seeded random state (`seed=42`) across PyTorch, NumPy, and Scikit-learn ensures deterministic model convergence.
4. **Hardware Efficiency:** Uses automatic mixed precision (AMP) and bounded streaming reads so that full multi-gigabyte PCAP pipelines train efficiently on consumer laptop GPUs.
5. **Transparency & Explainability:** Combines high predictive accuracy with 1D-CAM attributions to provide interpretable evidence for defense and cybersecurity analysts.

---

*Authored for the Centre for Artificial Intelligence and Robotics (CAIR), Defence Research and Development Organisation (DRDO).*
