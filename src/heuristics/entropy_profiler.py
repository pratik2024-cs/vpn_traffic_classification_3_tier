# This is Rule based + Heularstic model checkout
"""
Shannon Entropy & Structural Profiling Module
Location: src/heuristics/entropy_profiler.py

Implements:
1. Deep Packet Inspection (DPI) application-layer payload byte extraction.
2. Shannon Entropy Calculation:
   H = - sum(p_i * log2(p_i)) over byte distribution [0..255]
   Exact Likelihood Table (Presentation Slide 12):
     0.00 - 5.99 : Highly Likely NON-VPN (99.9%)
     6.00 - 7.19 : Likely NON-VPN (99.9%)
     7.20 - 7.89 : Likely VPN (94.0% - 98.0%)
     7.90 - 8.00 : Highly Likely VPN (94.0% - 98.0%)
3. Structural Profiling (Presentation Slide 13):
   - Unique packet sizes count
   - Top-3 packet size frequency dominance
   - Compound rule preventing encrypted video stream false positives (Loophole #2).
"""

import math
import collections
from typing import List, Dict, Any


def calculate_shannon_entropy(payload_bytes: bytes) -> float:
    """
    Calculates the Shannon Entropy of a byte array (0.0 to 8.0 bits/byte).
    H = - sum(p_i * log2(p_i))
    """
    if not payload_bytes:
        return 0.0

    total_len = len(payload_bytes)
    counts = collections.Counter(payload_bytes)

    entropy = 0.0
    for count in counts.values():
        prob = count / total_len
        entropy -= prob * math.log2(prob)

    return round(entropy, 4)


class EntropyProfiler:
    """
    Calculates information density and structural packet size distributions
    over captured transport flows.
    """

    def __init__(self, sample_limit: int = 500):
        self.sample_limit = sample_limit

    def profile_packets(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Profiles up to sample_limit data-carrying packets in a stream.
        
        Args:
            packets: List of packet dictionaries with keys:
                     ['packet_len', 'payload', 'proto']
            
        Returns:
            dict containing entropy metrics, size distributions, likelihood, and verdict.
        """
        total_payload_entropy = 0.0
        packets_with_payload = 0
        packet_sizes = []

        for pkt in packets:
            if packets_with_payload >= self.sample_limit:
                break

            payload = pkt.get("payload", b"")
            if len(payload) > 0:
                entropy = calculate_shannon_entropy(payload)
                total_payload_entropy += entropy
                packet_sizes.append(pkt.get("packet_len", len(payload)))
                packets_with_payload += 1

        if packets_with_payload == 0:
            return {
                "analyzed_packets": 0,
                "avg_payload_entropy": 0.0,
                "unique_packet_sizes": 0,
                "top_packet_sizes": [],
                "top1_dominance_pct": 0.0,
                "likelihood_status": "Highly Likely NON-VPN",
                "detection_accuracy": "99.9%",
                "verdict": "NON_VPN",
                "reason": "No data payloads found to analyze."
            }

        avg_entropy = round(total_payload_entropy / packets_with_payload, 4)
        unique_sizes = len(set(packet_sizes))

        # Size distribution
        size_counts = collections.Counter(packet_sizes).most_common(3)
        top1_size, top1_count = size_counts[0]
        top1_pct = round((top1_count / packets_with_payload) * 100, 1)

        formatted_top_sizes = []
        for size, count in size_counts:
            pct = round((count / packets_with_payload) * 100, 1)
            formatted_top_sizes.append({
                "size_bytes": size,
                "count": count,
                "percentage": pct
            })

        # Slide 12 Likelihood Status Mapping & Continuous Probability Calculation
        if avg_entropy < 5.00:
            likelihood_status = "Highly Likely NON-VPN"
            accuracy_str = "99.9%"
            base_prob = 0.01
            base_verdict = "NON_VPN"
        elif 5.00 <= avg_entropy < 6.00:
            likelihood_status = "Highly Likely NON-VPN"
            accuracy_str = "99.9%"
            base_prob = round(0.01 + ((avg_entropy - 5.0) / 1.0) * 0.09, 3)
            base_verdict = "NON_VPN"
        elif 6.00 <= avg_entropy < 7.20:
            likelihood_status = "Likely NON-VPN"
            accuracy_str = "99.9%"
            base_prob = round(0.10 + ((avg_entropy - 6.0) / 1.2) * 0.35, 3)
            base_verdict = "NON_VPN"
        elif 7.20 <= avg_entropy < 7.90:
            likelihood_status = "Likely VPN"
            accuracy_str = "94.0% – 98.0%"
            base_prob = round(0.65 + ((avg_entropy - 7.20) / 0.70) * 0.23, 3)
            base_verdict = "VPN"
        else:
            likelihood_status = "Highly Likely VPN"
            accuracy_str = "94.0% – 98.0%"
            base_prob = round(min(0.98, 0.88 + ((avg_entropy - 7.90) / 0.10) * 0.10), 3)
            base_verdict = "VPN"

        # Apply Compound Heuristic Guard against Encrypted Video Streams (Loophole #2):
        final_verdict = base_verdict
        final_prob = base_prob
        override_note = ""

        if base_verdict == "VPN":
            if top1_pct >= 50.0:
                final_prob = min(0.99, round(base_prob + 0.05, 3))
                final_verdict = "VPN"
                override_note = f"High entropy ({avg_entropy}) confirmed by strong MTU concentration ({top1_pct}% at {top1_size}B, Prob: {final_prob*100:.1f}%)."
            elif avg_entropy >= 7.90 and top1_pct >= 40.0:
                final_prob = min(0.98, round(base_prob + 0.03, 3))
                final_verdict = "VPN"
                override_note = f"Extremely high entropy ({avg_entropy}) with moderate concentration ({top1_pct}%, Prob: {final_prob*100:.1f}%)."
            elif unique_sizes > 50 and top1_pct < 40.0:
                # Loophole #2 safeguard triggered!
                final_prob = round(base_prob * 0.35, 3)
                final_verdict = "NON_VPN"
                override_note = f"Protected Video Stream: High entropy ({avg_entropy}) but high size diversity ({unique_sizes} sizes, top={top1_pct}%). Calibrated down (Prob: {final_prob*100:.1f}%)."
        else:
            if top1_pct >= 60.0:
                final_prob = min(0.55, round(base_prob + 0.15, 3))
                override_note = f"Moderate entropy ({avg_entropy}) with fixed frame concentration ({top1_pct}% at {top1_size}B)."

        return {
            "analyzed_packets": packets_with_payload,
            "avg_payload_entropy": avg_entropy,
            "unique_packet_sizes": unique_sizes,
            "top_packet_sizes": formatted_top_sizes,
            "top1_dominance_pct": top1_pct,
            "top1_dominant_size": top1_size,
            "likelihood_status": likelihood_status,
            "detection_accuracy": accuracy_str,
            "vpn_probability": final_prob,
            "vpn_probability_pct": round(final_prob * 100.0, 1),
            "guarantee_status": "PROBABILISTIC_INDICATOR (Shannon information density, non-guarantee)",
            "verdict": final_verdict,
            "override_note": override_note,
            "reason": f"Payload Entropy = {avg_entropy} bits/byte ({likelihood_status}, VPN Prob: {final_prob*100:.1f}%). Top size {top1_size}B represents {top1_pct}% of traffic."
        }
