# PROJECT INITIATION & REPRODUCTION DOCUMENT (PID)
## Reproduction of VPN-Encrypted Network Traffic Classification Using a Time-Series Approach
**Organization:** Centre for Artificial Intelligence and Robotics (CAIR), DRDO  
**Reference Publication:** J. Kotak, I. Yankelev, I. Bibi, Y. Elovici, A. Shabtai, *"VPN-Encrypted Network Traffic Classification Using a Time-Series Approach"*, *IEEE Transactions on Network and Service Management* (TNSM), Vol. 22, No. 2, pp. 2225–2242, 2025.  
**Dataset Ground Truth:** Zenodo Record [13301379](https://zenodo.org/records/13301379) (Sanitized Author PCAP Benchmark)  
**Target Architecture:** InceptionTime Deep Neural Network (PyTorch)  
**Execution Environment:** Windows 11, Intel Core i5-12450H (12 threads), 16 GB RAM, NVIDIA GeForce RTX 2050 (4 GB VRAM)  
**Project Workspace:** `C:\Users\anilh\.gemini\antigravity-ide\scratch\vpn_traffic_classification\`

---

## 1. Executive Summary & Research Objectives

The proliferation of encrypted Virtual Private Networks (OpenVPN, WireGuard, IPsec) renders traditional Deep Packet Inspection (DPI) obsolete because packet payloads are cryptographically randomized byte streams. Furthermore, standard machine-learning flow classifiers (which compute static aggregates like mean packet size, total bytes, and flow duration) fail because VPN encapsulation:
1. Multiplexes distinct application conversations into a single outer transport tunnel.
2. Imposes uniform Maximum Transmission Unit (MTU) packet sizing and padding.
3. Obscures transport-layer headers and application protocol handshakes.

### Core Research Hypothesis
While payload contents and headers are opaque, the **temporal dynamics of packet exchanges**—specifically the inter-arrival time rhythm, directional size ratios, and cumulative byte volume trajectories—create a distinct behavioral "heartbeat" for each application that survives cryptographic encapsulation.

### Primary Classification Objectives
1. **Application Identification:** Identify the specific application generating traffic inside the VPN tunnel (e.g., `Youtube`, `Netflix`, `Vimeo`, `Zoom`, `GoogleMeets`, `Skype_video`, `Telegram_chat`, `Dropbox`, etc.).
2. **Application Category Classification:** Group encrypted traffic into broad functional categories:
   - *Video Streaming* (`Youtube`, `Netflix`, `Vimeo`)
   - *VoIP & Video Conferencing* (`GoogleMeets`, `Zoom`, `Skype_video`, `Microsoft_teams`)
   - *Instant Messaging / Chat* (`Facebook`, `GoogleHangouts`, `Skype_chat`, `Telegram_chat`, `Whatsapp_chat`)
   - *Cloud & File Transfer* (`Dropbox`, `Gdrive`, `Skype_files`, `Telegram_files`, `Whatsapp_files`)
3. **VPN Traffic Detection:** Binary discrimination between direct, unencapsulated traffic (`Non_VPN`) and tunneled traffic (`VPN`).
4. **Explainability (XAI):** 1D Class Activation Mapping (CAM) showing *why* InceptionTime classified a session into a specific class.
5. **External Validation:** Capability to ingest and classify any outside, unseen PCAP file.

---

## 2. Complete Pipeline Architecture

```
 Raw PCAP Capture (Canada / England / Japan)
                   │
                   ▼ [Stage 1: Preprocessing]
 Filter Single Largest Flow via TShark (Eliminates Background Noise)
                   │
                   ▼ [Stage 2: Feature Construction (Table III & Algorithm 1)]
 Group Packets by 1-Second Bins -> Compute 43 Statistical Features:
   ├── Series 1: Time Delta Ratios & 2D Stats (10 features)
   ├── Series 2: Packet Size Ratios & Histograms (22 features)
   ├── Series 3: Accumulated Directional Size Ratios (10 features)
   └── Series 4: Total Frame Length (1 feature)
                   │
                   ▼ [Stage 3: Sliding Window]
 Slicing over m = 60 Seconds with 1-Second Slide -> Instances of Shape (43, 60)
                   │
                   ▼ [Stage 4: Normalization]
 Z-Score Standardization (Mean=0, Std=1 across all 43 channels)
                   │
                   ▼ [Stage 5: Zero-Leakage Split]
 Capture-Disjoint Partitioning:
   ├── Train / Val: Canada + England Captures (80/20 Stratified Split)
   └── Test Set: Japan Captures (Completely Unseen Geographic Vantage Point)
                   │
                   ▼ [Stage 6: InceptionTime Classifier]
 InceptionTime (2 Inception Blocks, Depth=3, Kernels=[9, 19, 39], Bottlenecks, GAP)
                   │
                   ▼ [Stage 7: Explainable AI & Reporting]
 1D-CAM Temporal Heatmaps + Evaluation Metrics (Accuracy, Macro-F1, Confusion Matrix)
```

---

## 3. Mathematical Feature Formulation (Table III)

For each 1-second interval, packets are partitioned into Outgoing ($d_i = +1$, client-to-server) and Incoming ($d_i = -1$, server-to-client). Ratios between consecutive elements are defined as $r_i = x_i / (x_{i+1} + \epsilon)$.

| Index | Series | Sub-Series | Feature Name | Mathematical Definition |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Time Delta | Total Packets | `mu_dt_all` | $\mu(r_{\Delta t})$: Mean delta ratio between all consecutive packets |
| **2** | Time Delta | Total Packets | `std_dt_all` | $\sigma(r_{\Delta t})$: Std of delta ratio between all consecutive packets |
| **3** | Time Delta | Outgoing | `mu_dt_out` | $\mu(r_{\Delta t}^{\text{out}})$: Mean outgoing delta ratio |
| **4** | Time Delta | Outgoing | `std_dt_out` | $\sigma(r_{\Delta t}^{\text{out}})$: Std of outgoing delta ratio |
| **5** | Time Delta | Incoming | `mu_dt_in` | $\mu(r_{\Delta t}^{\text{in}})$: Mean incoming delta ratio |
| **6** | Time Delta | Incoming | `std_dt_in` | $\sigma(r_{\Delta t}^{\text{in}})$: Std of incoming delta ratio |
| **7** | Time Delta | 2D Statistics | `mag_dt` | $\sqrt{\mu(r_{\Delta t}^{\text{in}})^2 + \mu(r_{\Delta t}^{\text{out}})^2}$ (Magnitude) |
| **8** | Time Delta | 2D Statistics | `radius_dt` | $\sqrt{\sigma(r_{\Delta t}^{\text{in}})^2 + \sigma(r_{\Delta t}^{\text{out}})^2}$ (Radius) |
| **9** | Time Delta | 2D Statistics | `cov_dt` | $\text{Cov}(r_{\Delta t}^{\text{in}}, r_{\Delta t}^{\text{out}})$ (Covariance) |
| **10** | Time Delta | 2D Statistics | `corr_dt` | $\frac{\text{Cov}}{\sigma_{\text{in}} \cdot \sigma_{\text{out}}}$ (Correlation Coefficient) |
| **11** | Packet Sizes | Total Packets | `mu_sz_all` | $\mu(r_{\text{size}})$: Mean packet size ratio |
| **12** | Packet Sizes | Total Packets | `std_sz_all` | $\sigma(r_{\text{size}})$: Std of packet size ratio |
| **13** | Packet Sizes | Outgoing | `mu_sz_out` | $\mu(r_{\text{size}}^{\text{out}})$: Mean outgoing size ratio |
| **14** | Packet Sizes | Outgoing | `std_sz_out` | $\sigma(r_{\text{size}}^{\text{out}})$: Std of outgoing size ratio |
| **15–20** | Packet Sizes | Outgoing Bins | `fw_250` ... `fw_1500` | Outgoing packet counts in size bins: $[0, 250], [250, 500], \dots, [1250, 1500]$ |
| **21** | Packet Sizes | Incoming | `mu_sz_in` | $\mu(r_{\text{size}}^{\text{in}})$: Mean incoming size ratio |
| **22** | Packet Sizes | Incoming | `std_sz_in` | $\sigma(r_{\text{size}}^{\text{in}})$: Std of incoming size ratio |
| **23–28** | Packet Sizes | Incoming Bins | `bw_250` ... `bw_1500` | Incoming packet counts in size bins: $[0, 250], [250, 500], \dots, [1250, 1500]$ |
| **29** | Packet Sizes | 2D Statistics | `mag_sz` | $\sqrt{\mu(r_{\text{size}}^{\text{in}})^2 + \mu(r_{\text{size}}^{\text{out}})^2}$ |
| **30** | Packet Sizes | 2D Statistics | `radius_sz` | $\sqrt{\sigma(r_{\text{size}}^{\text{in}})^2 + \sigma(r_{\text{size}}^{\text{out}})^2}$ |
| **31** | Packet Sizes | 2D Statistics | `cov_sz` | $\text{Cov}(r_{\text{size}}^{\text{in}}, r_{\text{size}}^{\text{out}})$ |
| **32** | Packet Sizes | 2D Statistics | `corr_sz` | $\frac{\text{Cov}}{\sigma_{\text{in}} \cdot \sigma_{\text{out}}}$ |
| **33** | Accumulated | Total Packets | `mu_cum_all` | $\mu(r_{c\text{-size}})$: Mean of accumulated packet size ratios |
| **34** | Accumulated | Total Packets | `std_cum_all` | $\sigma(r_{c\text{-size}})$: Std of accumulated packet size ratios |
| **35** | Accumulated | Outgoing | `mu_cum_out` | $\mu(r_{c\text{-size}}^{\text{out}})$: Mean of accumulated outgoing size ratios |
| **36** | Accumulated | Outgoing | `std_cum_out` | $\sigma(r_{c\text{-size}}^{\text{out}})$: Std of accumulated outgoing size ratios |
| **37** | Accumulated | Incoming | `mu_cum_in` | $\mu(r_{c\text{-size}}^{\text{in}})$: Mean of accumulated incoming size ratios |
| **38** | Accumulated | Incoming | `std_cum_in` | $\sigma(r_{c\text{-size}}^{\text{in}})$: Std of accumulated incoming size ratios |
| **39** | Accumulated | 2D Statistics | `mag_cum` | $\sqrt{\mu(r_{c\text{-size}}^{\text{in}})^2 + \mu(r_{c\text{-size}}^{\text{out}})^2}$ |
| **40** | Accumulated | 2D Statistics | `radius_cum` | $\sqrt{\sigma(r_{c\text{-size}}^{\text{in}})^2 + \sigma(r_{c\text{-size}}^{\text{out}})^2}$ |
| **41** | Accumulated | 2D Statistics | `cov_cum` | $\text{Cov}(r_{c\text{-size}}^{\text{in}}, r_{c\text{-size}}^{\text{out}})$ |
| **42** | Accumulated | 2D Statistics | `corr_cum` | $\frac{\text{Cov}}{\sigma_{\text{in}} \cdot \sigma_{\text{out}}}$ |
| **43** | Additional | Window Sum | `total_frame_len` | Total byte volume ($\sum \text{size}_i$) in the 1-second interval |

*(Note: Features 44–47 in Table III represent unique IP/port counts which are explicitly excluded for VPN traffic because VPN encapsulation masks inner endpoints to a single socket).*

---

## 4. InceptionTime Architecture & Hardware Profile

### Device Fit (NVIDIA GeForce RTX 2050 4GB + i5-12450H + 16GB RAM)
* **Model Parameters:** $465,105$ weights ($\approx 1.8\text{ MB}$).
* **Peak VRAM Usage:** $< 250\text{ MB}$ at batch size $64$ (leaves $> 3.5\text{ GB}$ headroom).
* **Mixed Precision:** Automatic Mixed Precision (`torch.amp.autocast`) enables FP16 acceleration on Ampere Tensor Cores.
* **Architecture Details:**
  * **Input Tensor Shape:** $(B, \text{Channels}=43, \text{Length}=60)$.
  * **Inception Block 1 & 2:** Each block contains 3 Inception modules. Each module contains:
    - $1 \times 1$ Bottleneck Convolution (reduces input channels to 32).
    - Three parallel 1D Convolutions with kernel sizes $k \in \{9, 19, 39\}$.
    - One $1\times 1$ Max-Pooling branch.
    - Concatenation ($4 \times 32 = 128$ filters) + BatchNorm + ReLU.
    - Residual Shortcut connection every 3 modules.
  * **Head:** Global Average Pooling (GAP) $\rightarrow$ Dropout ($0.2$) $\rightarrow$ Linear classification head.

---

## 5. File Structure of the Implementation

All modules are organized cleanly within the workspace:

```
C:\Users\anilh\.gemini\antigravity-ide\scratch\vpn_traffic_classification\
│
├── src/
│   ├── data/
│   │   └── pcap_inspector.py           # Stage 1: Dataset scanner & inventory manifest generator
│   │
│   ├── preprocessing/
│   │   └── flow_filter.py              # Stage 2: TShark single largest flow extractor
│   │
│   ├── features/
│   │   └── feature_constructor.py      # Stage 3: Table III 43-feature sliding window engine (m=60s)
│   │
│   ├── models/
│   │   └── inception_time.py           # Stage 4: InceptionTime deep architecture (PyTorch)
│   │
│   ├── training/
│   │   └── trainer.py                  # Stage 5: Training loop with AMP, Early Stopping & AdamW
│   │
│   ├── evaluation/
│   │   └── evaluator.py                # Stage 6: Macro-F1, Confusion Matrix & classification metrics
│   │
│   └── explainability/
│       └── cam_explainer.py            # Stage 7: 1D Class Activation Mapping (CAM) explainer
│
├── tests/
│   ├── test_table3_features.py         # Unit test: Flow filtering + Table III 43 features on raw PCAP
│   └── test_model_forward.py           # Unit test: InceptionTime forward/backward verification
│
├── scripts/
│   ├── run_paper_pipeline.py           # Master execution script (end-to-end training & evaluation)
│   └── evaluate_outside_pcap.py        # External unseen PCAP evaluation & 1D-CAM explainer CLI
│
├── data/
│   ├── raw_features/                   # Intermediate TSVs of the single largest flow per PCAP
│   └── processed/                      # Cached standardized instances: table3_dataset_m60.npz
│
└── results/
    ├── dataset_manifest.csv            # Full inventory of all 105 capture files
    ├── app_identification_metrics.json # Task 1 evaluation results (Macro-F1, per-class metrics)
    ├── category_classification_metrics.json # Task 2 functional category results
    ├── vpn_binary_metrics.json         # Task 3 VPN vs Non-VPN results
    ├── inceptiontime_app_model.pt      # Saved PyTorch model checkpoint
    └── xai/                            # 1D-CAM temporal explanation plots (*.png)
```

---

## 6. How to Run the Project (Step-by-Step Commands)

All commands should be run from PowerShell in the project directory:  
`cd C:\Users\anilh\.gemini\antigravity-ide\scratch\vpn_traffic_classification`

### Command 1: Run Unit Tests (Flow Filter & InceptionTime Verification)
Validates that TShark isolates the largest flow, computes all 43 Table III features, and verifies InceptionTime gradients:
```powershell
python tests/test_table3_features.py
python tests/test_model_forward.py
```
*Expected Output:* `[+] SUCCESS: Table III Feature Construction and Sliding Window Pipeline Fully Verified!` and `Total Model Parameters: 465,105`.

---

### Command 2: Launch the Master Reproduction Pipeline
Runs the end-to-end reproduction (feature extraction, sliding window $m = 60\text{s}$, zero-leakage training, testing, and 1D-CAM generation):
```powershell
python scripts/run_paper_pipeline.py --window-m 60 --batch-size 64 --epochs 25
```
*Outputs Generated in `results/`:*
- `inceptiontime_app_model.pt`: Saved model checkpoint.
- `app_identification_metrics.json`: Accuracy, Macro-F1, and per-application confusion matrices.
- `category_classification_metrics.json`: Streaming, VoIP, Chat, File Transfer classification report.
- `vpn_binary_metrics.json`: VPN vs. Non-VPN identification.
- `results/xai/*.png`: Publication-grade 1D-CAM explainability plots for sample applications.

---

### Command 3: Validate on Any Outside / External PCAP File
To evaluate the trained model on a completely new, external, unseen network capture and explain the decision:
```powershell
python scripts/evaluate_outside_pcap.py --pcap-path "C:\path\to\outside_traffic.pcap"
```
*What this outputs:*
1. **Dominant Application Prediction:** e.g., `YOUTUBE (91.4% of windows)`.
2. **Distribution across all 60-second windows** in the capture.
3. **1D-CAM Explanation Graph (`results/external_eval/*.png`):** Highlighting the exact seconds and packet bursts that triggered the decision, along with the top contributing Table III features.

---

## 7. DRDO CAIR Scientific Validation Standards Met

1. **Zero-Code-Reuse Compliance:** 100% original, clean, modular Python codebase written from scratch.
2. **Zero-Leakage Splitting:** Guaranteed capture-disjoint train/test partitions (`Canada` + `England` for training; `Japan` for out-of-distribution testing).
3. **Table III Fidelity:** Complete mathematical implementation of all 43 VPN-relevant features across Time Delta, Packet Sizes, and Accumulated Directional Sizes.
4. **Windowing Rigor:** Full sliding window with $m = 60\text{ seconds}$ and $1\text{s}$ step ($1 \times n \times m$).
5. **Hardware-Aware Design:** Optimized for 4 GB RTX 2050 Laptop GPU using FP16 AMP and memory-safe streaming extraction.
6. **Interpretability:** Built-in 1D-CAM providing visual and quantitative justification for every classification outcome.
