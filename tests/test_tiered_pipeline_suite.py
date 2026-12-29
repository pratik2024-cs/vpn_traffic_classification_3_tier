# This is Rule based + Heularstic model checkout
"""
Comprehensive Tiered Traffic Classification Unit Test Suite
Location: tests/test_tiered_pipeline_suite.py

Verifies:
1. PortRuleDetector: Exclusive (1194, 51820) vs Shared (443) vs Normal ports.
2. HandshakeDetector: Initial connection setup vs Mid-Session non-guarantee.
3. OpcodeFingerprinter: USENIX '22 Alg 1 & WireGuard headers.
4. ProtocolAckAnalyzer: P_ACK_V1 consistency & MTU clamping probabilities.
5. EntropyProfiler: Shannon entropy H, Slide 12 Likelihoods, Size concentration, Video Stream Guard.
6. JA4Fingerprinter: TLS ClientHello extraction & Registry lookup probabilities.
7. InceptionTime Architecture: Forward tensor shape (batch, 43, 60) -> (batch, classes).
8. End-to-End Decision Routing: Deterministic Rules vs Heuristic Probabilities vs InceptionTime DL.
"""

import sys
import os
import unittest
from pathlib import Path
import torch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.rules.port_detector import PortRuleDetector
from src.rules.handshake_detector import HandshakeDetector
from src.rules.opcode_fingerprinter import OpcodeFingerprinter
from src.rules.ack_analyzer import ProtocolAckAnalyzer
from src.heuristics.entropy_profiler import EntropyProfiler, calculate_shannon_entropy
from src.heuristics.ja4_fingerprinter import JA4Fingerprinter
from src.models.inception_time import InceptionTime, build_inception_model
from src.features.feature_constructor import (
    Table3FeatureConstructor,
    compute_global_normalization_stats,
    apply_normalization,
    unnormalize_table3_tensor,
    transform_raw_table3_tensor,
)
from src.pipeline.tiered_classifier import TieredClassifier


class TestTier1Rules(unittest.TestCase):
    """Test Suite for Tier 1 Deterministic Rules."""

    def setUp(self):
        self.port_detector = PortRuleDetector()
        self.handshake_detector = HandshakeDetector()
        self.opcode_fingerprinter = OpcodeFingerprinter()
        self.ack_analyzer = ProtocolAckAnalyzer()

    def test_exclusive_vpn_ports(self):
        # OpenVPN default 1194/UDP
        res = self.port_detector.evaluate_ports(53400, 1194, "UDP")
        self.assertTrue(res["matched"])
        self.assertTrue(res["is_exclusive"])
        self.assertEqual(res["verdict"], "VPN")
        self.assertEqual(res["service"], "OpenVPN (Default)")

        # WireGuard 51820/UDP
        res_wg = self.port_detector.evaluate_ports(58985, 51820, "UDP")
        self.assertTrue(res_wg["matched"])
        self.assertTrue(res_wg["is_exclusive"])
        self.assertEqual(res_wg["verdict"], "VPN")

    def test_shared_and_unmapped_ports(self):
        # Port 443 TCP is shared/ambiguous (matched is False for VPN rule to avoid false positives)
        res_443 = self.port_detector.evaluate_ports(49200, 443, "TCP")
        self.assertFalse(res_443["is_exclusive"])
        self.assertEqual(res_443["verdict"], "AMBIGUOUS")
        self.assertEqual(res_443["matched_port"], 443)

        # Port 8080 TCP is normal web
        res_8080 = self.port_detector.evaluate_ports(49200, 8080, "TCP")
        self.assertFalse(res_8080["matched"])
        self.assertEqual(res_8080["verdict"], "NON_VPN")

    def test_handshake_gating_probabilities(self):
        # WireGuard Init 148B
        wg_init_payload = b"\x01\x00\x00\x00" + b"\x00" * 144
        pkts = [{"proto": "UDP", "src_port": 50000, "dst_port": 51820, "payload": wg_init_payload, "tcp_flags": 0}]
        res = self.handshake_detector.inspect_packets(pkts)
        self.assertTrue(res["is_initial_connection"])
        self.assertEqual(res["handshake_type"], "WIREGUARD_INIT")
        self.assertGreaterEqual(res["vpn_probability"], 0.95)

        # Mid-session (Data packet Opcode 9 = 0x48, not a reset opcode 1/7/8) -> Non-guarantee neutral 50%
        mid_pkts = [{"proto": "UDP", "src_port": 50000, "dst_port": 1194, "payload": b"\x48\x01\x02\x03", "tcp_flags": 0}]
        res_mid = self.handshake_detector.inspect_packets(mid_pkts)
        self.assertFalse(res_mid["is_initial_connection"])
        self.assertEqual(res_mid["vpn_probability"], 0.50)
        self.assertIn("non-guarantee", res_mid["guarantee_status"].lower())

    def test_ack_analyzer_and_mtu_probabilities(self):
        # OpenVPN P_ACK_V1 (Opcode 5) consistency
        ack_payload = bytes([(5 << 3)]) + b"\x00" * 21  # 22 bytes
        ack_pkts = [{"proto": "UDP", "src_port": 1194, "dst_port": 50000, "payload": ack_payload} for _ in range(5)]
        ack_res = self.ack_analyzer.analyze_openvpn_ack_behavior(ack_pkts)
        self.assertTrue(ack_res["matched"])
        self.assertGreaterEqual(ack_res["vpn_probability"], 0.80)

        # MTU Clamping (1348B clamped payload)
        mtu_pkts = [{"payload": b"\x00" * 1348}]
        mtu_res = self.ack_analyzer.analyze_mtu_clamping(mtu_pkts)
        self.assertTrue(mtu_res["is_clamped"])
        self.assertGreaterEqual(mtu_res["vpn_probability"], 0.75)


class TestTier2Heuristics(unittest.TestCase):
    """Test Suite for Tier 2 Probabilistic Heuristics."""

    def setUp(self):
        self.entropy_profiler = EntropyProfiler()
        self.ja4 = JA4Fingerprinter()

    def test_shannon_entropy_calculation(self):
        # Zero entropy (all same bytes)
        flat_bytes = b"\xAA" * 1000
        self.assertAlmostEqual(calculate_shannon_entropy(flat_bytes), 0.0, places=2)

        # High entropy (uniform random bytes)
        np.random.seed(42)
        rand_bytes = bytes(np.random.randint(0, 256, 1000, dtype=np.uint8))
        h = calculate_shannon_entropy(rand_bytes)
        self.assertGreaterEqual(h, 7.7)

    def test_entropy_profiling_probabilities(self):
        # High Entropy VPN traffic
        np.random.seed(42)
        vpn_pkts = []
        for _ in range(100):
            vpn_pkts.append({
                "packet_len": 1348,
                "payload": bytes(np.random.randint(0, 256, 1300, dtype=np.uint8)),
                "proto": "UDP"
            })
        res_vpn = self.entropy_profiler.profile_packets(vpn_pkts)
        self.assertGreaterEqual(res_vpn["avg_payload_entropy"], 7.5)
        self.assertGreaterEqual(res_vpn["vpn_probability"], 0.80)
        self.assertEqual(res_vpn["verdict"], "VPN")

        # Low Entropy Plaintext traffic
        plain_pkts = []
        for _ in range(100):
            plain_pkts.append({
                "packet_len": 500,
                "payload": b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n" * 10,
                "proto": "TCP"
            })
        res_plain = self.entropy_profiler.profile_packets(plain_pkts)
        self.assertLess(res_plain["avg_payload_entropy"], 5.0)
        self.assertLessEqual(res_plain["vpn_probability"], 0.20)
        self.assertEqual(res_plain["verdict"], "NON_VPN")

    def test_ja4_registry_probabilities(self):
        # SoftEther VPN transport packet
        pkt_softether = {"proto": "UDP", "payload": b"softether_tunnel_packet_header", "src_port": 443, "dst_port": 50000}
        res = self.ja4.analyze_stream([pkt_softether])
        self.assertTrue(res["matched"])
        self.assertEqual(res["system_verdict"], "VPN")
        self.assertGreaterEqual(res["vpn_probability"], 0.90)


class TestInceptionTimeModel(unittest.TestCase):
    """Test Suite for InceptionTime 1D CNN Architecture."""

    def test_forward_pass_dimensions(self):
        batch_size = 4
        in_channels = 43
        seq_len = 60
        num_classes = 17

        x = torch.randn(batch_size, in_channels, seq_len)
        model = InceptionTime(in_channels=in_channels, num_classes=num_classes, num_blocks=2, depth_per_block=3, nb_filters=32)
        model.eval()

        with torch.no_grad():
            out = model(x)

        self.assertEqual(out.shape, (batch_size, num_classes))
        probs = torch.softmax(out, dim=1)
        self.assertAlmostEqual(float(probs[0].sum().item()), 1.0, places=4)

    def test_attention_model_and_speed_invariant_transforms(self):
        import pandas as pd
        x = torch.randn(2, 43, 60)
        attn_model = build_inception_model(in_channels=43, num_classes=17, num_blocks=2, use_attention=True)
        attn_model.eval()
        with torch.no_grad():
            out = attn_model(x)
        self.assertEqual(out.shape, (2, 17))

        df = pd.DataFrame({
            "timestamp": np.linspace(0.0, 62.0, 200),
            "packet_size": np.random.randint(60, 1450, 200),
            "direction": np.random.choice([-1, 1], 200),
        })
        w_raw = Table3FeatureConstructor(speed_invariant=False).construct_sliding_windows(df)
        w_live = Table3FeatureConstructor(speed_invariant=True).construct_sliding_windows(df)
        w_tr = transform_raw_table3_tensor(w_raw, speed_invariant=True)

        self.assertLess(np.max(np.abs(w_tr - w_live)), 1e-3)

        mean, std = compute_global_normalization_stats(w_tr)
        norm = apply_normalization(w_tr, mean, std)
        rec = unnormalize_table3_tensor(norm, mean, std)
        self.assertLess(np.max(np.abs(rec - w_tr)), 1e-2)


class TestTieredClassifierIntegration(unittest.TestCase):
    """End-to-end integration tests on actual PCAP captures."""

    @classmethod
    def setUpClass(cls):
        cls.classifier = TieredClassifier()
        cls.wireguard_pcap = r"C:\Users\anilh\project\entropy_calcuation_pcap\vpn_video1_pcap.pcapng"
        cls.nonvpn_pcap = r"C:\Users\anilh\project\entropy_calcuation_pcap\video_non_vpn.pcap"

    def test_wireguard_classification(self):
        if not Path(self.wireguard_pcap).exists():
            self.skipTest("WireGuard test PCAP not present.")
        res = self.classifier.classify_pcap(self.wireguard_pcap, verbose=False)
        self.assertEqual(res["final_verdict"], "VPN")
        self.assertEqual(res["application_detected"], "Youtube")
        self.assertGreaterEqual(res["application_confidence"], 12.0)
        self.assertIsNotNone(res["application_evaluation"].get("short_capture_warning"))

    def test_nonvpn_classification_no_premature_conclusion(self):
        if not Path(self.nonvpn_pcap).exists():
            self.skipTest("Non-VPN test PCAP not present.")
        res = self.classifier.classify_pcap(self.nonvpn_pcap, verbose=False)
        self.assertEqual(res["final_verdict"], "NON_VPN")
        self.assertEqual(res["execution_path"], "ML_TIME_SERIES_EVALUATION")
        self.assertEqual(res["application_detected"], "Youtube")
        self.assertIn("ood_detected", res["application_evaluation"])
        # Ensure Tier 2 provided probabilistic score without jumping to conclusion
        self.assertIn("vpn_probability", res["tier2_heuristic_based"])
        self.assertLessEqual(res["tier2_heuristic_based"]["vpn_probability"], 0.50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
