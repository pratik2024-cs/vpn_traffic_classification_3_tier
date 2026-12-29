# Tiered Network Traffic Classification: Rule-Based, Heuristic, and Deep Learning Pipeline

> **Notice:** This is Rule based + Heularstic model checkout  
> *Academic Baseline: Presentation Slides 1–16 & IEEE TNSM 2025 Time-Series Approach*

---

## 1. Executive Summary & Training Data Verification

### Were both VPN and Non-VPN PCAPs used during training for InceptionTime Application Detection?
**YES, ABSOLUTELY.**  
Both VPN and Non-VPN PCAPs were comprehensively balanced and used across all 17 applications:
- **Total Instances in Training Set (`table3_dataset_m60.npz`)**: `14,985` 60-second sliding windows.
  - **VPN Tunnels**: `7,800` windows (**52.1%**)
  - **Non-VPN Traffic**: `7,185` windows (**47.9%**)
- **Raw PCAP Dataset Manifest (`results/dataset_manifest.csv`)**:
  - `52` VPN PCAP captures
  - `53` Non-VPN PCAP captures
- **Per-Application Cross-Tabulation**: Every single application (YouTube, Netflix, Zoom, Teams, Google Meets, Skype, WhatsApp, Dropbox, GDrive, etc.) contains both native Non-VPN and VPN-tunneled training samples (e.g., YouTube: 355 Non-VPN + 450 VPN windows; Zoom: 450 Non-VPN + 450 VPN windows; Google Meets: 450 Non-VPN + 450 VPN windows).

---

## 2. End-to-End Operational Workflow

```
                          [ Input PCAP / PCAPNG File ]
                                       │
        ┌──────────────────────────────┴──────────────────────────────┐
        ▼                                                             ▼
 [ Tier 1: Rule-Based Inspection ]             [ Tier 2: Heuristic Analysis ]
  • Exclusive IANA Port Mapping (1194, 51820)   • Shannon Entropy H = -Σ p_i log2(p_i)
  • Initial Handshake Gating (SYN, Reset, Init) • Top-1 Packet Size Dominance %
  • USENIX '22 Opcode Alg 1 (OpenVPN)           • JA4 Registry (SoftEther vs Chrome)
  • ACK Length & MTU Clamping Checks            • Video Stream Guard (Entropy + Size)
        │                                                             │
        └──────────────────────────────┬──────────────────────────────┘
                                       ▼
                         [ Combined Decision Routing ]
                                       │
 ┌──────────────────────┬──────────────┴──────────────┬──────────────────────┐
 │                      │                             │                      │
 ▼                      ▼                             ▼                      ▼
[ CASE C: Both VPN ]   [ CASE A: Tier 1 VPN ]        [ CASE B: Tier 2 VPN ] [ CASE D: Neither VPN ]
• Dual-Tier Confirmed   • Identified via Port/Opcode  • Stealth / Obfuscated • Ambiguous / Non-VPN
• Combined Rationale   • Handshake verified          • Non-standard port    • Routed to ML Fallback
 └──────────┬───────────┴──────────────┬──────────────┴──────────┬───────────┘
            │                          │                         │
            ▼                          ▼                         ▼
 [ InceptionTime App DL ]   [ InceptionTime App DL ]  [ InceptionTime Binary + App DL ]
 (Infer App inside Tunnel)  (Infer App inside Tunnel) (Confirm Non-VPN & Identify App)
            │                          │                         │
            └──────────────────────────┼─────────────────────────┘
                                       ▼
                       [ Multi-Modal Output Generation ]
                       1. Rich Terminal Summary Dashboard + Confusion Matrices
                       2. Structured JSON Verdict (`results/tiered_eval/verdict_*.json`)
                       3. Markdown / PDF Dossier Report (`results/tiered_eval/report_*.md`)
```

---

## 3. Detailed Stage-by-Stage Methodology

### Stage 1: Port Number & Opcode Fingerprinting
1. Checks exclusive IANA registered VPN ports:
   - `1194/UDP` or `1194/TCP`: OpenVPN (IANA 2005)
   - `51820/UDP`: WireGuard (RFC 9438)
   - `1723/TCP`: PPTP Control Channel (RFC 2637) + GRE 47
   - `500/UDP` & `4500/UDP`: IPsec IKEv1/IKEv2 & NAT-T
2. Inspects payload opcodes:
   - **OpenVPN**: Evaluates USENIX Security '22 Algorithm 1. Initial opcodes must be Client Reset (`1` or `7`) and Server Reset (`2` or `8`), followed by control (`4`), ACK (`5`), and data (`9`), with no reset recurrence once established.
   - **WireGuard**: First 4 bytes must be `01 00 00 00` (Handshake Initiation, 148 bytes) or `02 00 00 00` (Response, 92 bytes).
3. If matched: Confirms `VPN`, calculates Accuracy, F1, and Confusion Matrix, outputs rule explainability, and passes immediately to InceptionTime for **Application Detection** inside the tunnel.

### Stage 2: Handshake Gating, ACK Analyzer & Heuristics (Probabilistic Non-Guarantees)
If not confirmed by Stage 1 deterministic rules (e.g. shared port 443 HTTPS or non-standard dynamic ports):
1. **Probabilistic Nature (No Jumping to Conclusions)**:
   Handshake Gating, ACK Analyzer, MTU Clamping, Shannon Entropy, and JA4 Fingerprints are **probabilistic indicators** that compute continuous likelihood scores ($0.0$ to $1.0$). They do **NOT** definitively guarantee VPN or Non-VPN status.
2. **Handshake Gating**: Inspects lead packets for TCP SYN flags, OpenVPN Reset opcodes, or WireGuard Init headers. If missing, marks state as `Mid-Session Capture` (Prob: 50% neutral) to prevent false negatives.
3. **ACK Analyzer (`P_ACK_V1`) & MTU Clamping**:
   - Validates if OpenVPN `P_ACK_V1` (Opcode 5) packets appear with uniform small lengths (20–30 bytes) without TLS records (Slide 11, Prob: 85–92%).
   - Evaluates encapsulation overhead clamping between $1280$ and $1420$ bytes (Prob: 78%).
4. **Shannon Entropy Profiling**: Calculated on raw application-layer payload bytes:
   $$H(X) = - \sum_{i=0}^{255} p(x_i) \log_2 p(x_i)$$
   Maps continuous likelihood based on Slide 12 benchmarks ($<6.00$: Non-VPN, $6.00-7.19$: Normal Web, $7.20-8.00$: VPN).
5. **Structural Concentration**: Tracks Top-1 packet size dominance. True tunnels exhibit high concentration ($\ge 50\%$, typically $\sim 85\%$ on Slide 13), whereas native media streams exhibit diffuse distributions ($< 36\%$). Video stream guard prevents false positives.
6. **JA4 TLS Fingerprint**: Matches TLS ClientHello against `vpn_and_bots.csv` (Prob: 92%) vs `clean_browsers.csv` (Prob: 8%).
7. **Weighted Aggregate Likelihood**: Synthesizes all behavioral indicators into a combined `vpn_probability_pct`.
8. **Decision Routing Guarantee**: Because heuristics do not guarantee status, **the pipeline never jumps to a premature conclusion based on heuristics alone**. Any flow lacking an authoritative deterministic rule is evaluated by **InceptionTime Deep Learning** over 43 Table III features to establish the final binary decision.

### Stage 3: InceptionTime Time-Series Binary Detection
For ambiguous flows or heuristic Non-VPN validation:
1. Isolates primary flow and extracts **43 Table III features** over 60-second sliding windows.
2. Evaluates with trained InceptionTime binary model.
3. Outputs window-level Accuracy, Precision, Recall, F1-Score, and a $2 \times 2$ Confusion Matrix ($\begin{pmatrix} TN & FP \\ FN & TP \end{pmatrix}$).
4. Generates 1D-CAM explainability heatmaps showing temporal packet bursts and top contributing Table III features.

### Stage 4: InceptionTime Application Detection (17 Classes)
1. Predicts the dominant application across 17 classes (YouTube, Netflix, Vimeo, Google Meets, Zoom, Teams, Skype, WhatsApp, Telegram, Dropbox, GDrive).
2. Computes Overall Accuracy, Macro F1, Weighted F1, and the full Multi-Class Confusion Matrix.
3. Generates 1D-CAM heatmap visual attribution.

---

## 4. CLI Execution Commands

```bash
# Basic execution with auto ground-truth detection from filename
python scripts/evaluate_tiered_pcap.py "path/to/capture.pcapng"

# Specify explicit ground-truth labels for metric matrix and confusion matrix calculation
python scripts/evaluate_tiered_pcap.py "path/to/capture.pcapng" --gt-vpn VPN --gt-app Youtube

# Run on native Non-VPN stream
python scripts/evaluate_tiered_pcap.py "C:\Users\anilh\project\entropy_calcuation_pcap\video_non_vpn.pcap" --gt-app Youtube

# Run on WireGuard VPN stream
python scripts/evaluate_tiered_pcap.py "C:\Users\anilh\project\entropy_calcuation_pcap\vpn_video1_pcap.pcapng" --gt-app Youtube
```

### Outputs Generated in `results/tiered_eval/`:
1. **Interactive Terminal Table + Confusion Matrices**: Rendered live using Python's `rich` library.
2. **Structured JSON File**: `verdict_<pcap_name>.json`
3. **Exportable Markdown Report**: `report_<pcap_name>.md`
4. **1D-CAM Activation Heatmaps**: `vpn_binary_explanation_<pcap_name>.png` and `app_explanation_<pcap_name>.png`

---

## 5. Enhanced Cross-Domain Ensemble & Speed-Invariant Updates

To improve cross-geographic generalization across unseen captures (Train: Canada + England $\rightarrow$ Test: Japan, `4,681` windows across `17` apps) while preserving **zero data leakage**:

- **Speed-Invariant Table III Features (`src/features/feature_constructor.py`)**:
  - Normalized outgoing/incoming packet-size histogram bins (channels `14:20`, `22:28`) into per-direction fractional distributions (`count / n_pkts`).
  - Normalized channel `42` (`total_frame_len`) into `avg_bytes_per_pkt` (`bytes / n_pkts`).
  - Added `unnormalize_table3_tensor` and `transform_raw_table3_tensor` so cached `.npz` training datasets and live PCAP inference match bit-for-bit across all 43 channels.
- **SE-Attention + Focal Loss + Mixup Ensemble (`src/models/inception_time.py`, `scripts/train_app_enhanced.py`)**:
  - Added `SEBlock`, `InceptionTimeAttention`, and shared `build_inception_model` factory.
  - Combines VPN + Non-VPN training data (`10,304` source samples, strict Train-only Z-score stats from `8,243` training windows), probability-averaged multi-seed ensemble (`app_model_ensemble.pt`), and vectorized test-time augmentation (`TTA`).
- **OOD Margin Detection (`src/pipeline/tiered_classifier.py`)**:
  - Flags `ood_detected=True` and `"Low Confidence (Ambiguous Margin)"` when top-2 softmax margin $< 0.15$ (e.g., short zero-padded captures).

### Verified Cross-Country Benchmark (Unseen Japan Test Set — 4,681 Samples, 17 Classes)

| Method / Script | Japan Accuracy | Macro F1 | Key Artifacts |
| :--- | :---: | :---: | :--- |
| Baseline `InceptionTime` (VPN-only) | `24.04%` | `0.2118` | `results/app_identification_metrics.json` |
| DANN + AdaBN (`scripts/domain_adversarial_train.py`) | `28.75%` | `0.2829` | `results/dann_training/dann_results.json` |
| SSL Contrastive Pre-train + FT (`scripts/self_supervised_pretrain.py`) | `39.84%` | `0.3490` | `results/ssl_pretrain/ssl_results.json` |
| **SE-InceptionTime Ensemble + TTA (`scripts/train_app_enhanced.py`)** | **`46.36%`** | **`0.3887`** | `results/app_enhanced/app_model_ensemble.pt` |
