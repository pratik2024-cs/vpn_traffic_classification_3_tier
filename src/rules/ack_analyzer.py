# This is Rule based + Heularstic model checkout
"""
Protocol ACK and MTU Clamping Analyzer
Location: src/rules/ack_analyzer.py

Implements:
1. OpenVPN P_ACK_V1 Analysis (Presentation Slide 11):
   - Detection of similarly sized P_ACK packets without TLS payload during handshake.
2. MTU / Size Ceiling Clamping Analysis:
   - Evaluates encapsulation overhead where packet sizes clamp below standard 1460-byte MSS ceiling.
Important: ACK consistency and MTU clamping are heuristic indicators that output
probabilistic likelihood scores (e.g. 0.0 to 1.0) and do NOT guarantee VPN or Non-VPN.
"""

from typing import List, Dict, Any
import collections

OPCODE_ACK_V1 = 5


class ProtocolAckAnalyzer:
    """
    Analyzes packet stream for protocol ACK signatures and MTU encapsulation clamping.
    Outputs probabilistic evidence rather than an absolute binary guarantee.
    """

    def __init__(self, sample_size: int = 200):
        self.sample_size = sample_size

    def analyze_openvpn_ack_behavior(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Inspects P_ACK_V1 (Opcode 5) packets.
        OpenVPN P_ACK packets carry no TLS payload and typically have identical small lengths (e.g. 20-30 bytes).
        """
        ack_sizes = []
        non_ack_sizes = []

        for pkt in packets[:self.sample_size]:
            proto = pkt.get("proto")
            if proto in ("TCP", "UDP"):
                is_tcp = (proto == "TCP")
                payload = pkt.get("payload", b"")
                offset = 2 if is_tcp else 0
                if len(payload) > offset:
                    opcode = payload[offset] >> 3
                    if opcode == OPCODE_ACK_V1:
                        ack_sizes.append(len(payload))
                    else:
                        non_ack_sizes.append(len(payload))

        if len(ack_sizes) >= 3:
            size_counts = collections.Counter(ack_sizes)
            most_common_size, most_common_count = size_counts.most_common(1)[0]
            consistency_ratio = most_common_count / len(ack_sizes)

            if consistency_ratio >= 0.75:
                prob = round(min(0.92, 0.50 + consistency_ratio * 0.45), 2)
                return {
                    "matched": True,
                    "service": "OpenVPN P_ACK",
                    "ack_count": len(ack_sizes),
                    "dominant_ack_size": most_common_size,
                    "consistency_pct": round(consistency_ratio * 100, 1),
                    "vpn_probability": prob,
                    "guarantee_status": "PROBABILISTIC_INDICATOR (High consistency P_ACK pattern, non-guarantee)",
                    "reason": f"Observed {len(ack_sizes)} OpenVPN P_ACK_V1 packets with {consistency_ratio*100:.1f}% length consistency ({most_common_size}B) without TLS payload (Prob: {prob*100:.0f}%)."
                }

        # Moderate count or low consistency
        if len(ack_sizes) > 0:
            prob = 0.55
            reason = f"Detected {len(ack_sizes)} possible P_ACK_V1 packets but below 75% consistency threshold (Prob: 55%)."
        else:
            prob = 0.50
            reason = "No P_ACK_V1 packets observed (Neutral probability: 50%)."

        return {
            "matched": False,
            "service": None,
            "ack_count": len(ack_sizes),
            "vpn_probability": prob,
            "guarantee_status": "PROBABILISTIC_INDICATOR (Insufficient ACK pattern, non-guarantee)",
            "reason": reason
        }

    def analyze_mtu_clamping(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Checks if the maximum packet payload size is clamped below typical Ethernet MSS (1460 bytes)
        due to VPN tunnel encapsulation overhead (typically 1280 - 1420 bytes).
        """
        payload_sizes = [len(p.get("payload", b"")) for p in packets[:self.sample_size] if len(p.get("payload", b"")) > 0]

        if not payload_sizes:
            return {
                "is_clamped": False,
                "max_size": 0,
                "vpn_probability": 0.50,
                "guarantee_status": "PROBABILISTIC_INDICATOR (No payload data, non-guarantee)",
                "reason": "No payload data"
            }

        max_payload = max(payload_sizes)
        is_clamped = (1280 <= max_payload <= 1420)

        if is_clamped:
            prob = 0.78
            reason = f"Payload maximum {max_payload}B exhibits VPN encapsulation clamping (1280-1420B range, Prob: 78%)."
        elif max_payload > 1460:
            prob = 0.20  # Likely local segmentation offload (TSO/GRO)
            reason = f"Max payload {max_payload}B exceeds MSS 1460B (segmentation offload, Prob: 20%)."
        else:
            prob = 0.40  # Standard unencapsulated MSS
            reason = f"Max payload {max_payload}B standard MSS (Prob: 40%)."

        return {
            "is_clamped": is_clamped,
            "max_payload_size": max_payload,
            "typical_mss": 1460,
            "overhead_bytes": 1460 - max_payload if is_clamped else 0,
            "vpn_probability": prob,
            "guarantee_status": "PROBABILISTIC_INDICATOR (MTU clamping heuristic, non-guarantee)",
            "reason": reason
        }
