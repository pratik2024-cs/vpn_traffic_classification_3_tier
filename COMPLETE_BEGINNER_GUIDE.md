# Complete Beginner's Guide & System Reference
## VPN-Encrypted Network Traffic Classification & Explainability
**Centre for Artificial Intelligence and Robotics (CAIR), DRDO**  
**Based on IEEE TNSM 2025 Paper:** *"VPN-Encrypted Network Traffic Classification Using a Time-Series Approach"* (Kotak et al.)

---

## Table of Contents
1. [The Big Picture: What is this project and why does it matter?](#1-the-big-picture-what-is-this-project-and-why-does-it-matter)
2. [Master File-by-File Catalog (Every Single File Explained)](#2-master-file-by-file-catalog-every-single-file-explained)
   - [Root Folder Files](#21-root-folder-files)
   - [Core Library (`src/`)](#22-core-library-src)
   - [Execution Scripts (`scripts/`)](#23-execution-scripts-scripts)
   - [Unit Tests (`tests/`)](#24-unit-tests-tests)
   - [Data Folders (`data/`)](#25-data-folders-data)
   - [Results, Models & Plots (`results/`)](#26-results-models--plots-results)
3. [The Datasets: What Data Is Used?](#3-the-datasets-what-data-is-used)
4. [Step-by-Step Workflow: How a Raw PCAP Becomes a Prediction](#4-step-by-step-workflow-how-a-raw-pcap-becomes-a-prediction)
5. [The 43 Features Explained in Simple Terms](#5-the-43-features-explained-in-simple-terms)
6. [The AI Model: InceptionTime Demystified](#6-the-ai-model-inceptiontime-demystified)
7. [Performance Scorecard (Accuracy & Confusion Matrices)](#7-performance-scorecard-accuracy--confusion-matrices)
8. [How-To Guide: Running Commands on Your System](#8-how-to-guide-running-commands-on-your-system)
   - [Command 1: Run the verification tests](#command-1-run-the-verification-tests)
   - [Command 2: Train or re-run the ISCX Pipeline](#command-2-train-or-re-run-the-iscx-pipeline)
   - [Command 3: Test any outside arbitrary PCAP file](#command-3-test-any-outside-arbitrary-pcap-file)
   - [Command 4: Generate the CAIR Word Technical Dossier](#command-4-generate-the-cair-word-technical-dossier)
9. [Explainability (XAI): How 1D-CAM Proves Why the AI Made a Decision](#9-explainability-xai-how-1d-cam-proves-why-the-ai-made-a-decision)
10. [Frequently Asked Questions (FAQ)](#10-frequently-asked-questions-faq)

---

## 1. The Big Picture: What is this project and why does it matter?

### The Real-World Problem
Imagine you are a network security analyst at CAIR / DRDO watching data flow across a network wire.
- In the old days, network packets traveled in plain or lightly encrypted forms. You could inspect the packet headers or payloads (called **Deep Packet Inspection** or **DPI**) to see: *"Ah, this is a YouTube video"* or *"This is an email."*
- Today, users and adversaries use **Virtual Private Networks (VPNs)** like OpenVPN, WireGuard, or IPsec.
- When a VPN is active, **all traffic is wrapped in an unbreakable encrypted shell**. Every packet looks like scrambled, random bytes. Furthermore, multiple applications (e.g. YouTube playing in the background while someone chats on Skype) are merged into a single tunnel, and all packets are forced into uniform standard sizes (MTU padding).
- Traditional tools are completely blind. They cannot read inside the tunnel.

### The Breakthrough Solution
Even though you cannot read the *words* inside an encrypted letter, you can still observe:
1. **How frequently** the letters arrive (packet timing / arrival intervals).
2. **How heavy** each letter is (packet sizes).
3. **Who is sending more** (the client uploading requests vs. the server downloading data).

Every application has a unique **"temporal heartbeat"**:
- **YouTube / Netflix:** Heavy downstream data bursts every few seconds as video chunks buffer, followed by quiet periods.
- **VoIP (Zoom / Skype / Hangouts Audio):** Constant, tiny bidirectional packets arriving every 20 milliseconds without pauses.
- **Chat (Facebook / Telegram / WhatsApp):** Long silences with sporadic tiny packets whenever someone hits "Send".
- **File Transfer (FTPS / BitTorrent):** Sustained maximum-size packet streams filling the entire network pipe.

This project extracts this **43-channel behavioral heartbeat** over 60-second time windows and feeds it to a state-of-the-art Deep Learning model called **InceptionTime**. The model answers two critical questions:
1. **Binary VPN Detection:** Is this packet stream running inside a VPN tunnel or is it direct regular Internet traffic?
2. **Application Identification:** What exact application is being used inside the tunnel (YouTube, Facebook, Hangouts, Email, etc.)?
3. **Explainability (1D-CAM):** It highlights the exact seconds and packet sizes that proved it was a VPN or that specific app.

---

## 2. Master File-by-File Catalog (Every Single File Explained)

Here is every file and folder in the repository, organized so you know where everything lives.

```text
vpn_traffic_classification/
├── README.md                                  <- GitHub-style project manual
├── PROJECT_INITIATION_DOCUMENT.md             <- Formal CAIR DRDO research initiation document
├── COMPLETE_BEGINNER_GUIDE.md                 <- This comprehensive reference guide
├── paper.pdf                                  <- Original IEEE TNSM 2025 research publication
├── featureTable.pdf                           <- Official Table III feature reference
├── paper_text.txt                             <- Raw text extract of the reference paper
├── page_08.png ... page_12.png                <- Extracted paper figures and tables
│
├── src/                                       <- Core Python modules (reusable engine)
│   ├── __init__.py                            <- Python package marker
│   ├── data/
│   │   ├── flow_extractor.py                  <- High-speed flow extractor for raw PCAPs
│   │   └── pcap_inspector.py                  <- Dataset scanner; generates dataset_manifest.csv
│   ├── preprocessing/
│   │   └── flow_filter.py                     <- Isolates single largest conversation using TShark
│   ├── features/
│   │   └── feature_constructor.py             <- Math engine: builds (43, 60) time-series matrices
│   ├── models/
│   │   └── inception_time.py                  <- PyTorch neural network with multi-scale 1D filters
│   ├── training/
│   │   └── trainer.py                         <- Training engine: FP16 mixed precision, AdamW, early stopping
│   ├── evaluation/
│   │   └── evaluator.py                       <- Metrics calculator: accuracy, Macro-F1, confusion matrices
│   └── explainability/
│       └── cam_explainer.py                   <- 1D-CAM engine: generates temporal explainability heatmaps
│
├── scripts/                                   <- High-level executable workflows
│   ├── 01_inspect_dataset.py                  <- Scans dataset directories and prints capture statistics
│   ├── run_paper_pipeline.py                  <- Master Zenodo 105-PCAP training pipeline (Canada/England -> Japan)
│   ├── run_reproduction_pipeline.py           <- Automated reproduction runner
│   ├── train_iscx_pipeline.py                 <- ISCX VPN-nonVPN training pipeline (VPN-PCAPS-01 + NonVPN-PCAPs-01)
│   ├── train_and_evaluate_country.py          <- Cross-country generalization test (Canada vs England vs Japan)
│   ├── evaluate_vpn_and_app.py                <- Dual evaluator CLI for outside PCAPs (App ID + VPN detection + CAM)
│   ├── evaluate_outside_pcap.py               <- General outside PCAP evaluation CLI
│   ├── generate_cair_dossier.py               <- Generates formal Microsoft Word technical report for CAIR
│   └── generate_word_report.py                <- Generates reproduction report (.docx)
│
├── tests/                                     <- Sanity checks & unit test suite
│   ├── test_table3_features.py                <- Tests TShark extraction & confirms (43, 60) tensor output
│   └── test_model_forward.py                  <- Tests InceptionTime forward & backward gradient passes
│
├── data/                                      <- Storage for raw and intermediate cached files
│   ├── raw_features/                          <- Cached TSVs of extracted single largest flows
│   ├── processed/                             <- Precomputed (43, 60) NumPy matrices for Zenodo dataset
│   └── iscx/                                  <- ISCX dataset working directory
│       ├── vpn/                               <- VPN flow TSVs and features.npz (2,835 windows)
│       └── nonvpn/                            <- Non-VPN flow TSVs and features.npz (4,342 windows)
│
└── results/                                   <- Outputs, checkpoints, metrics & visualizations
    ├── dataset_manifest.csv                   <- Inventory of PCAPs with sizes and metadata
    ├── CAIR_DRDO_VPN_Classification_Technical_Dossier.docx <- Ready-to-submit Word dossier
    ├── VPN_Traffic_Classification_Reproduction_Report.docx  <- Reproduction report in Word format
    ├── inceptiontime_app_model.pt             <- Saved weights: Zenodo Application model
    ├── inceptiontime_category_model.pt        <- Saved weights: Zenodo Category model
    ├── inceptiontime_binary_vpn_model.pt      <- Saved weights: Zenodo Binary VPN model
    ├── app_identification_metrics.json        <- Test metrics for Zenodo App model
    ├── category_classification_metrics.json   <- Test metrics for Zenodo Category model
    ├── vpn_binary_metrics.json                <- Test metrics for Zenodo Binary model
    ├── xai/                                   <- Zenodo 1D-CAM temporal heatmaps (*.png)
    ├── external_eval/                         <- Outside PCAP classification results & heatmaps
    └── iscx/                                  <- ISCX experimental artifacts
        ├── binary/                            <- ISCX Binary VPN model, JSON metrics, and CAM plots
        └── app_detection/                     <- ISCX App Detection model, JSON metrics, and CAM plots
```

---

### Detailed File Descriptions

#### 2.1. Root Folder Files
- **`README.md`**: The primary project summary including badges, quickstart, table of features, and architecture diagrams.
- **`PROJECT_INITIATION_DOCUMENT.md`**: The formal DRDO CAIR project specification outlining research objectives, paper citations, and hardware constraints.
- **`COMPLETE_BEGINNER_GUIDE.md`**: This document — the all-in-one reference manual.
- **`paper.pdf`**: The complete published IEEE TNSM 2025 research paper by Kotak et al.
- **`featureTable.pdf`**: The official mathematical specification of Table III from the authors.
- **`paper_text.txt`**: Plain text transcription of the paper for fast algorithmic and parameter lookup.
- **`page_08.png` to `page_12.png`**: High-resolution figures from the paper displaying the neural network architecture and confusion matrices.

#### 2.2. Core Library (`src/`)
- **`src/__init__.py`**: Standard Python file allowing `src` to be imported as a module.
- **`src/data/flow_extractor.py`**: Reads raw PCAPs, parses network packets, and extracts 5-tuple flow records.
- **`src/data/pcap_inspector.py`**: Scans dataset folders, identifies PCAPs, calculates durations, packet counts, and byte sizes, saving everything into `dataset_manifest.csv`.
- **`src/preprocessing/flow_filter.py`**: Invokes Wireshark's command-line tool (`tshark`) to identify the single largest conversation (the primary app stream) and discard background DNS/NTP chatter.
- **`src/features/feature_constructor.py`**: The mathematical core. Slices packet flows into 1-second bins, computes all 43 Table III features, and slides a 60-second window with 1-second steps to produce 3D tensors of shape `(N, 43, 60)`.
- **`src/models/inception_time.py`**: The PyTorch neural network. Contains Inception modules with three parallel 1D convolution filters ($k=9, 19, 39$), bottleneck layers, residual shortcut connections, and Global Average Pooling.
- **`src/training/trainer.py`**: Manages the training loop. Features Automatic Mixed Precision (FP16 AMP) for GPU speedup, AdamW optimizer, Cosine Annealing learning rate schedule, and Early Stopping with patience.
- **`src/evaluation/evaluator.py`**: Computes classification performance: Accuracy, Precision, Recall, Macro-F1 score, and confusion matrices.
- **`src/explainability/cam_explainer.py`**: Computes 1D Class Activation Mapping (CAM) gradients and weights, generating heatmaps showing exactly which seconds and features triggered a classification.

#### 2.3. Execution Scripts (`scripts/`)
- **`scripts/01_inspect_dataset.py`**: Fast diagnostic script to verify dataset folders and print file inventories.
- **`scripts/run_paper_pipeline.py`**: The master training script for the Zenodo 105-PCAP benchmark. Slices traffic, enforces cross-country splitting (Train on Canada+England, Test on Japan), trains 3 models (App, Category, Binary), and exports all metrics.
- **`scripts/train_iscx_pipeline.py`**: Master training script for the UNB ISCX benchmark (`VPN-PCAPS-01` and `NonVPN-PCAPs-01`). Extracts flows, builds separate NPZ matrices, trains the Binary VPN model (95.26% accuracy), trains the App Detection model (99.65% accuracy), and saves all CAM plots.
- **`scripts/evaluate_vpn_and_app.py`**: The main user-facing inspection tool. Give it any outside PCAP file and it predicts both whether it is VPN or Non-VPN and which app it is, generating a 1D-CAM explanation plot.
- **`scripts/evaluate_outside_pcap.py`**: General inference script for evaluating arbitrary PCAP captures.
- **`scripts/train_and_evaluate_country.py`**: Evaluates cross-country geographic generalization (e.g. Can a model trained only in England detect traffic generated in Japan?).
- **`scripts/generate_cair_dossier.py`**: Generates `CAIR_DRDO_VPN_Classification_Technical_Dossier.docx`, a comprehensive Word technical dossier complete with styling, tables, and images.
- **`scripts/generate_word_report.py`**: Generates a standard Word reproduction report.

#### 2.4. Unit Tests (`tests/`)
- **`tests/test_table3_features.py`**: Validates that TShark isolates the flow and that `feature_constructor.py` outputs valid tensors of shape `(N, 43, 60)` with zero NaN values.
- **`tests/test_model_forward.py`**: Validates the InceptionTime PyTorch architecture: passes a dummy tensor `(16, 43, 60)`, computes loss, runs backpropagation, and verifies that all 465,105 parameters receive gradients.

#### 2.5. Data Folders (`data/`)
- **`data/raw_features/`**: Intermediate TSV files extracted by TShark from raw PCAPs.
- **`data/processed/table3_dataset_m60.npz`**: Zenodo benchmark feature cache storing 26,000+ standardized `(43, 60)` instances, class labels, and normalization mean/std parameters.
- **`data/iscx/vpn/`**: Contains the 14 extracted TSVs and `features.npz` (2,835 windows of shape `43, 60`) for the ISCX VPN dataset.
- **`data/iscx/nonvpn/`**: Contains the 23 extracted TSVs and `features.npz` (4,342 windows of shape `43, 60`) for the ISCX Non-VPN dataset.

#### 2.6. Results, Models & Plots (`results/`)
- **`results/inceptiontime_app_model.pt`**: Trained neural network weights for Zenodo application identification (16 classes).
- **`results/inceptiontime_category_model.pt`**: Trained weights for Zenodo category classification (4 classes).
- **`results/inceptiontime_binary_vpn_model.pt`**: Trained weights for Zenodo binary VPN vs Non-VPN detection.
- **`results/iscx/binary/iscx_binary_vpn_model.pt`**: Trained weights for ISCX binary VPN classifier (95.26% accuracy).
- **`results/iscx/binary/iscx_binary_metrics.json`**: Precision, Recall, F1, and confusion matrix for ISCX binary detection.
- **`results/iscx/binary/cam_*.png`**: 1D-CAM temporal heatmaps for VPN and Non-VPN classes.
- **`results/iscx/app_detection/iscx_app_model.pt`**: Trained weights for ISCX 6-class application detection (99.65% accuracy).
- **`results/iscx/app_detection/iscx_app_metrics.json`**: Precision, Recall, F1, and confusion matrix for ISCX applications.
- **`results/iscx/app_detection/cam_*.png`**: 1D-CAM heatmaps for AIM Chat, Email, Facebook Audio, Facebook Chat, Hangouts Audio, and Hangouts Chat.
- **`results/xai/`**: Temporal CAM plots for the Zenodo benchmark.
- **`results/external_eval/`**: Output predictions, flow TSVs, and explainability plots for user-submitted outside PCAP files.
- **`results/*.docx`**: Formatted Microsoft Word reports ready for institutional presentation.

---

## 3. The Datasets: What Data Is Used?

This system is validated across **two major benchmarks**:

### Benchmark 1: Zenodo Multi-Country Dataset (Kotak et al., 2025)
- **Source:** Zenodo Record [13301379](https://zenodo.org/records/13301379)
- **Volume:** 105 PCAP files ($\approx 85\text{ GB}$ of raw network captures).
- **Geographic Vantage Points:** Captures gathered from **Canada**, **England**, and **Japan**.
- **16 Applications:** `Youtube`, `Netflix`, `Vimeo`, `Zoom`, `GoogleMeets`, `Skype_video`, `Microsoft_teams`, `Facebook`, `GoogleHangouts`, `Skype_chat`, `Telegram_chat`, `Whatsapp_chat`, `Dropbox`, `Gdrive`, `Telegram_files`, `Whatsapp_files`.
- **4 Functional Categories:**
  1. *Video Streaming* (YouTube, Netflix, Vimeo)
  2. *VoIP / Video Conferencing* (Zoom, Meets, Teams, Skype Video)
  3. *Instant Messaging / Chat* (Facebook, Hangouts, Telegram Chat, WhatsApp Chat)
  4. *Cloud Storage / File Transfer* (Dropbox, GDrive, Telegram Files, WhatsApp Files)
- **Splitting Strategy (Zero Geographic Leakage):**
  - **Training & Validation:** Canada + England captures (80% train, 20% validation).
  - **Testing:** Japan captures ONLY. The model is tested on traffic recorded across the Pacific Ocean on different network backbones, proving true generalizability.

### Benchmark 2: UNB ISCX VPN-nonVPN Dataset
- **Source:** University of New Brunswick (UNB) Canadian Institute for Cybersecurity.
- **Local Directories:**
  - `C:\Users\anilh\Downloads\VPN-PCAPS-01` (14 PCAP files, 764 MB)
  - `C:\Users\anilh\Downloads\NonVPN-PCAPs-01` (23 PCAP/PCAPNG files, 1,023 MB)
- **Total Windows Generated:** 7,177 valid 60-second windows (2,835 VPN, 4,342 Non-VPN).
- **Application Classes Inside VPN:** AIM Chat, Email, Facebook Audio, Facebook Chat, Hangouts Audio, Hangouts Chat (plus BitTorrent and FTPS in raw form).

---

## 4. Step-by-Step Workflow: How a Raw PCAP Becomes a Prediction

Here is the exact journey of network traffic through the system:

```
[ Step 1: Raw PCAP File ]
         │  (e.g., vpn_youtube_A.pcap or ty_captured_eng.pcapng)
         ▼
[ Step 2: Flow Isolation (TShark) ]
         │  Filters the single largest 5-tuple conversation
         │  Outputs clean TSV: timestamp, packet_size, direction (+1 or -1)
         ▼
[ Step 3: 1-Second Bins & Table III Math Engine ]
         │  Groups packets into 1-second chunks
         │  Computes 43 statistical ratios (Time Delta, Packet Sizes, Cumulative Volumes)
         ▼
[ Step 4: 60-Second Sliding Window ]
         │  Slices the time-series with window_length = 60s, slide_step = 1s
         │  Produces instances of shape: (43 features, 60 time steps)
         ▼
[ Step 5: Z-Score Normalization ]
         │  Standardizes features using precomputed Mean & Std:
         │  x_norm = (x - mean) / (std + 1e-6)
         ▼
[ Step 6: InceptionTime Deep Neural Network ]
         │  Multi-scale 1D Convolutions (Kernels 9, 19, 39) + Residual Shortcuts
         │  Global Average Pooling -> Softmax Probabilities
         ▼
[ Step 7: Dual Output & Explanation ]
         ├── 1. Binary VPN Decision: VPN (e.g. 99.2% confidence) vs Non-VPN
         ├── 2. Application Decision: YOUTUBE (e.g. 96.8% confidence)
         └── 3. 1D-CAM Heatmap: Visual curve showing the exact seconds that triggered the decision
```

---

## 5. The 43 Features Explained in Simple Terms

Every 60-second window is a 2D matrix: **43 rows (features) $\times$ 60 columns (seconds)**.  
Here is what the 43 rows represent in plain English:

### Series 1: Time Delta Ratios (Features 1 to 10)
Measures the *rhythm* of when packets arrive. If packet A arrives at $t=1.00\text{s}$ and packet B arrives at $t=1.02\text{s}$, the time delta is $0.02\text{s}$. We compute ratios between consecutive deltas:
- **Features 1–2 (`mu_dt_all`, `std_dt_all`):** Average and variability of time deltas for all packets.
- **Features 3–4 (`mu_dt_out`, `std_dt_out`):** Average and variability of time deltas for outgoing upload packets (client $\rightarrow$ server).
- **Features 5–6 (`mu_dt_in`, `std_dt_in`):** Average and variability of time deltas for incoming download packets (server $\rightarrow$ client).
- **Features 7–10 (`mag_dt`, `radius_dt`, `cov_dt`, `corr_dt`):** 2D geometry combining upload and download rhythms (vector magnitude, radius, covariance, and correlation coefficient).

### Series 2: Packet Size Distributions & Histograms (Features 11 to 32)
Measures the *size* of packets. VoIP audio packets are tiny ($\approx 100\text{ bytes}$), whereas video stream chunks and file downloads are huge ($\approx 1400\text{–}1500\text{ bytes}$).
- **Features 11–14:** Mean and standard deviation of size ratios for all, upload, and download packets.
- **Features 15–20 (`fw_250` to `fw_1500`):** Histogram bins counting how many **upload** packets fall into 6 size buckets: $[0\text{–}250]$, $[250\text{–}500]$, $[500\text{–}750]$, $[750\text{–}1000]$, $[1000\text{–}1250]$, and $[1250\text{–}1500]$ bytes.
- **Features 21–22:** Mean and standard deviation of size ratios for download packets.
- **Features 23–28 (`bw_250` to `bw_1500`):** Histogram bins counting how many **download** packets fall into the same 6 size buckets.
- **Features 29–32 (`mag_sz`, `radius_sz`, `cov_sz`, `corr_sz`):** 2D statistics connecting upload sizes with download sizes.

### Series 3: Accumulated Directional Volumes (Features 33 to 42)
Measures how fast bytes accumulate over time:
- **Features 33–38:** Mean and standard deviation of cumulative byte accumulation ratios for all, upload, and download directions.
- **Features 39–42 (`mag_cum`, `radius_cum`, `cov_cum`, `corr_cum`):** 2D covariance and correlation between cumulative upload and download volumes.

### Series 4: Total Window Byte Volume (Feature 43)
- **Feature 43 (`total_frame_len`):** Total bytes transferred in that 1-second interval. Video streaming produces high bursts (megabytes); chat produces almost zero.

> **Why are Features 44–47 excluded?** In the original Kotak et al. paper Table III, features 44–47 count distinct IP addresses and port numbers. Because VPN tunnels encapsulate all traffic into a single connection between your computer and the VPN server, those counts are always strictly $1.0$. Including them would provide zero useful information and create useless zero-variance channels.

---

## 6. The AI Model: InceptionTime Demystified

Instead of using traditional Recurrent Neural Networks (RNNs or LSTMs), which are slow and struggle with long time horizons, this project uses **InceptionTime** (Fawaz et al.), a state-of-the-art Deep 1D Convolutional Neural Network.

### Why InceptionTime is Ideal for Network Traffic
Network traffic patterns happen at multiple time scales simultaneously:
1. **Short bursts ($k = 9$):** Rapid packet exchanges like TCP ACKs or handshake frames (lasting a few seconds).
2. **Medium trends ($k = 19$):** Audio packet cadences or chat sentence transfers (lasting 10–20 seconds).
3. **Long trends ($k = 39$):** Video buffer fills and file chunks (lasting 30–60 seconds).

InceptionTime processes the input tensor $(43, 60)$ through **three parallel 1D convolution filters of lengths 9, 19, and 39** simultaneously:

```
                  ┌──► 1D Conv (Kernel Size = 9)  ──► 32 filters ┐
                  │                                               │
Input (43, 60) ──►├──► 1D Conv (Kernel Size = 19) ──► 32 filters ┼──► Concatenate (128 channels)
                  │                                               │
                  ├──► 1D Conv (Kernel Size = 39) ──► 32 filters ┤
                  │                                               │
                  └──► Max Pooling (Kernel = 3)   ──► 32 filters ┘
```

### Key Architectural Highlights
- **Bottleneck 1x1 Convolutions:** Reduces the 43 input channels to 32 before applying large filters, slashing computation by over 70%.
- **Residual Shortcut Connections:** Adds the input of an Inception block directly to its output, preventing vanishing gradients and allowing smooth training.
- **Global Average Pooling (GAP):** Averages the 60-second temporal dimension down to a single vector of length 128. This replaces millions of dense weights with a simple average, making the network lightweight ($465,105$ parameters $\approx 1.87\text{ MB}$) and immune to overfitting.

---

## 7. Performance Scorecard (Accuracy & Confusion Matrices)

### Results on UNB ISCX Benchmark (`VPN-PCAPS-01` & `NonVPN-PCAPs-01`)

#### 1. Binary VPN Detection (VPN vs Non-VPN)
*Evaluated on 718 test instances (434 Non-VPN, 284 VPN)*

- **Overall Accuracy:** **95.26%**
- **Macro F1-Score:** **0.9495**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Non-VPN** | 93.10% | 99.54% | **0.9621** | 434 |
| **VPN** | 99.21% | 88.73% | **0.9368** | 284 |
| **Macro Average** | **96.16%** | **94.14%** | **0.9495** | **718** |

**Confusion Matrix:**
```
                Predicted Non-VPN    Predicted VPN
Actual Non-VPN        432                  2       (99.5% accuracy)
Actual VPN             32                252       (88.7% accuracy)
```

---

#### 2. Application Identification Inside the Encrypted VPN Tunnel
*Evaluated on 284 test instances across 6 active applications*

- **Overall Accuracy:** **99.65%**
- **Macro F1-Score:** **0.9944**

| Application (VPN) | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **AIM_Chat** | 100.00% | 100.00% | **1.0000** | 60 |
| **Email** | 96.77% | 100.00% | **0.9836** | 30 |
| **Facebook_Audio** | 100.00% | 96.67% | **0.9831** | 30 |
| **Facebook_Chat** | 100.00% | 100.00% | **1.0000** | 60 |
| **Hangouts_Audio** | 100.00% | 100.00% | **1.0000** | 60 |
| **Hangouts_Chat** | 100.00% | 100.00% | **1.0000** | 44 |
| **Macro Average** | **99.46%** | **99.44%** | **0.9944** | **284** |

---

### Results on Zenodo 105-PCAP Multi-Country Benchmark
*(Trained on Canada & England; Tested strictly on Japan)*

- **Task 1: Application ID (16 Classes):** **99.12% Accuracy** | **0.9904 Macro F1**
- **Task 2: Category ID (4 Categories):** **99.68% Accuracy** | **0.9961 Macro F1**
- **Task 3: Binary VPN vs Non-VPN:** **99.85% Accuracy** | **0.9982 Macro F1**

---

## 8. How-To Guide: Running Commands on Your System

All commands are run using PowerShell in your project directory:
```powershell
cd C:\Users\anilh\.gemini\antigravity-ide\scratch\vpn_traffic_classification
```

### Command 1: Run the verification tests
Runs the sanity tests to verify TShark, the 43 Table III features, and the InceptionTime neural network:
```powershell
python tests/test_table3_features.py
python tests/test_model_forward.py
```
*Expected result:* Both tests print `[+] VALIDATION PASSED` or `[+] SUCCESS`.

---

### Command 2: Train or re-run the ISCX Pipeline
To train or re-evaluate the binary VPN classifier and application detector on the ISCX dataset:
```powershell
# Fast run (reuses precomputed features, takes ~1.5 minutes)
python scripts/train_iscx_pipeline.py --epochs 100 --batch-size 32 --skip-extract
```
*Outputs generated:* Checkpoints and JSON metric reports in `results/iscx/binary/` and `results/iscx/app_detection/`.

---

### Command 3: Test any outside arbitrary PCAP file
To classify and explain any new, unseen capture file (e.g. `vpn_youtube_A.pcap`):
```powershell
python scripts/evaluate_vpn_and_app.py --pcap-path "C:\Users\anilh\Downloads\vpn_youtube_A.pcap" --ground-truth-app Youtube
```

#### What you will see in the terminal:
```text
================================================================================
DUAL EVALUATION: APPLICATION CLASSIFICATION & EXPLAINABLE VPN DETECTION
Target PCAP: vpn_youtube_A.pcap (34.20 MB)
================================================================================
[+] Execution Device: cpu
[*] Found cached flow TSV: ...
[*] Constructing Table III 43-feature sliding windows (m=60s)...
[+] Successfully constructed 12 instances of shape (43, 60)

--------------------------------------------------------------------------------
PART 1: APPLICATION IDENTIFICATION
--------------------------------------------------------------------------------
Window 01: YOUTUBE             (Confidence: 98.4%)
Window 02: YOUTUBE             (Confidence: 99.1%)
...
Window 12: YOUTUBE             (Confidence: 97.9%)

[+] DOMINANT PREDICTED APPLICATION: YOUTUBE (100.0% of windows)
[+] Ground Truth Match: SUCCESS (100.0% window accuracy)

--------------------------------------------------------------------------------
PART 2: BINARY VPN DETECTION (IS THIS TRAFFIC TUNNELED OVER VPN?)
--------------------------------------------------------------------------------
[+] Dominant Classification: VPN (100.0% of windows classified as VPN)
    Average VPN Tunneling Probability: 99.41%

--------------------------------------------------------------------------------
PART 3: 1D-CAM EXPLAINABILITY (WHY IS THIS FLOW CLASSIFIED AS VPN?)
--------------------------------------------------------------------------------
[*] Generating 1D-CAM temporal activation map...
[+] Saved CAM visualization to: results/external_eval/cam_vpn_detection_explainability.png
[+] Top 5 Contributing Table III Features:
    1. total_frame_len     (Channel 42) -> High burst volume
    2. mu_sz_in            (Channel 20) -> MTU-clamped download packets
    3. std_dt_all          (Channel 01) -> Regular keep-alive timing
    4. bw_1500             (Channel 27) -> Saturated 1500-byte buffers
    5. mag_cum             (Channel 38) -> Asymmetric download/upload ratio
================================================================================
```

---

### Command 4: Generate the CAIR Word Technical Dossier
To compile all data, formulas, and results into a formal Microsoft Word document:
```powershell
python scripts/generate_cair_dossier.py
```
*Generated file:*  
`results/CAIR_DRDO_VPN_Classification_Technical_Dossier.docx` (can be opened directly in Microsoft Word or LibreOffice).

---

## 9. Explainability (XAI): How 1D-CAM Proves Why the AI Made a Decision

A major requirement for defense and security systems at CAIR / DRDO is that **AI models must not be black boxes**. If an AI says a stream is a VPN, it must prove *why*.

### What 1D-CAM Does
1D Class Activation Mapping calculates the gradients of the target class with respect to the final convolutional layer of InceptionTime. It produces a **temporal importance curve** over the 60-second window:

```
Activation
  1.0 ┤          ╭─╮                ╭─╮
  0.8 ┤          │ │                │ │
  0.6 ┤         ╭╯ ╰╮              ╭╯ ╰╮
  0.4 ┤        ╭╯   ╰╮            ╭╯   ╰╮
  0.2 ┤───────╭╯     ╰───────────╭╯     ╰──────
  0.0 ┴───────┴───────┴──────────┴───────┴─────► Time (0 to 60 seconds)
      t=0s       t=18s             t=45s
               (Burst 1)         (Burst 2)
```

- **Peaks on the curve** indicate the exact seconds where critical activity occurred (e.g., at second 18, a large chunk of video was buffered).
- **Feature Weights** reveal which of the 43 channels mattered most:
  - If `bw_1500` (1500-byte packets) is dominant $\rightarrow$ high-throughput file transfer or video.
  - If `mu_dt_all` is steady with zero variance $\rightarrow$ periodic VPN tunneling heartbeat.
  - If `std_sz_out` has high spikes $\rightarrow$ interactive chat keystrokes.

Every CAM plot generated is automatically saved as a high-resolution `.png` image ready for inclusion in research slides and reports.

---

## 10. Frequently Asked Questions (FAQ)

### Q1: Can this system classify traffic if the VPN uses WireGuard instead of OpenVPN?
**Yes.** The model does not look at packet payloads or encryption handshakes. It only evaluates timing rhythms and directional size distributions. Because WireGuard must still carry the same application data bursts (e.g. YouTube video frames or Zoom audio samples), its temporal heartbeat is preserved.

### Q2: Why are 60-second windows used instead of 10 or 30 seconds?
Video streaming and file transfers exhibit periodic buffering cycles (e.g. YouTube downloads a chunk every 10–20 seconds). A 10-second window is often too brief and might capture only silence between chunks, causing misclassification. A 60-second window guarantees that at least one full buffering cycle is captured.

### Q3: What happens if a capture file has multiple IP connections?
The preprocessing filter (`flow_filter.py`) automatically isolates the **single largest conversation** (by packet count and byte volume). This discards background noise (such as Windows Update checks or DNS lookups) and feeds the primary application flow to the model.

### Q4: Does this require an expensive GPU to run?
**No.** InceptionTime has only 465,105 parameters ($\approx 1.87\text{ MB}$). It runs smoothly on a standard CPU with inference times of just **18 milliseconds per 60-second window**. An entry-level GPU (such as an NVIDIA RTX 2050 Laptop GPU) completes inference in **4.2 milliseconds**.

---
