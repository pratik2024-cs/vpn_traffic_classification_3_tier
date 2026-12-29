"""
Flow Extractor and Time-Series Sequence Builder
Location: src/data/flow_extractor.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Description:
Converts raw PCAP/PCAPNG network packet streams into multivariate time-series sequences:
    Channel 0: Signed Packet Length (normalized by MTU 1500)
    Channel 1: Inter-Arrival Time (IAT) with log1p scaling
    Channel 2: Cumulative Byte Volume (normalized)
    Channel 3: Direction Indicator (+1 for Client->Server, -1 for Server->Client)
"""

import os
import struct
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Generator, Optional
import scapy.all as scapy


class FlowTimeSeriesExtractor:
    def __init__(
        self,
        sequence_length: int = 100,
        min_packets_per_flow: int = 10,
        mtu_normalization: float = 1500.0,
        time_scale_log: bool = True
    ):
        """
        Validation of Hyperparameters:
        - sequence_length (T=100): Preserves the first 100 packets of a session, capturing
          the key application negotiation, handshake, and initial burst behavior.
        - min_packets_per_flow (10): Discards brief scanning or empty handshakes that carry
          no application-level behavior.
        - mtu_normalization (1500): Standard Ethernet Maximum Transmission Unit to bound
          signed lengths to roughly [-1.0, 1.0].
        - time_scale_log (True): Inter-arrival times span 1e-6 to 10+ seconds. Applying
          log1p(dt) prevents extreme pauses from causing gradient explosions in InceptionTime.
        """
        self.seq_len = sequence_length
        self.min_pkts = min_packets_per_flow
        self.mtu = mtu_normalization
        self.time_scale_log = time_scale_log

    def extract_from_pcap(self, pcap_path: str, max_flows: Optional[int] = None) -> List[np.ndarray]:
        """
        Reads a PCAPNG/PCAP file sequentially using Scapy's PcapReader (memory-efficient generator)
        and sessionizes packets into bidirectional 5-tuple flows.
        """
        flows: Dict[Tuple, List[Tuple[float, int, int]]] = {}
        # flow_key: (ip_a, port_a, ip_b, port_b, proto) sorted
        # flow value: list of (timestamp, length, direction)

        try:
            reader = scapy.PcapReader(pcap_path)
            for pkt in reader:
                if not (pkt.haslayer(scapy.IP) or pkt.haslayer(scapy.IPv6)):
                    continue
                
                # Determine IP Layer
                if pkt.haslayer(scapy.IP):
                    ip_src = pkt[scapy.IP].src
                    ip_dst = pkt[scapy.IP].dst
                    proto = pkt[scapy.IP].proto
                else:
                    ip_src = pkt[scapy.IPv6].src
                    ip_dst = pkt[scapy.IPv6].dst
                    proto = pkt[scapy.IPv6].nh

                # Determine Transport Layer ports
                sport = 0
                dport = 0
                if pkt.haslayer(scapy.TCP):
                    sport = pkt[scapy.TCP].sport
                    dport = pkt[scapy.TCP].dport
                elif pkt.haslayer(scapy.UDP):
                    sport = pkt[scapy.UDP].sport
                    dport = pkt[scapy.UDP].dport

                # Total wire/IP packet length
                pkt_len = len(pkt)
                ts = float(pkt.time)

                # Canonical bidirectional flow key
                endpoint_a = (ip_src, sport)
                endpoint_b = (ip_dst, dport)
                
                if endpoint_a <= endpoint_b:
                    flow_key = (ip_src, sport, ip_dst, dport, proto)
                    direction = +1  # Forward (Client -> Server)
                else:
                    flow_key = (ip_dst, dport, ip_src, sport, proto)
                    direction = -1  # Backward (Server -> Client)

                if flow_key not in flows:
                    flows[flow_key] = []
                
                flows[flow_key].append((ts, pkt_len, direction))
            
            reader.close()
        except Exception as e:
            print(f"[!] Error reading {pcap_path}: {e}")
            return []

        # Convert flow packet sequences into standardized multivariate time-series tensors
        flow_matrices = []
        for flow_key, packets in flows.items():
            if len(packets) < self.min_pkts:
                continue

            # Sort strictly by timestamp
            packets.sort(key=lambda x: x[0])

            # Extract raw sequences
            timestamps = np.array([p[0] for p in packets], dtype=np.float64)
            lengths = np.array([p[1] for p in packets], dtype=np.float32)
            directions = np.array([p[2] for p in packets], dtype=np.float32)

            # Feature 0: Signed Packet Length normalized by MTU
            signed_lengths = (lengths * directions) / self.mtu

            # Feature 1: Inter-Arrival Time (IAT)
            iats = np.zeros_like(timestamps, dtype=np.float32)
            iats[1:] = np.diff(timestamps)
            iats[iats < 0] = 0.0  # Guard against non-monotonic clock skew
            if self.time_scale_log:
                iats = np.log1p(iats * 1000.0)  # log1p(milliseconds) for smooth gradient flow

            # Feature 2: Cumulative Directional Volume Progression
            cum_vol = np.cumsum(lengths * directions)
            cum_max = np.max(np.abs(cum_vol))
            cum_vol_norm = cum_vol / (cum_max + 1e-6)

            # Feature 3: Direction Indicator (+1.0 / -1.0)
            dir_features = directions

            # Stack into multivariate sequence: Shape (Num_Packets, Channels=4)
            # Channels: [Signed_Length, Scaled_IAT, Cum_Volume, Direction]
            flow_matrix = np.column_stack([
                signed_lengths,
                iats,
                cum_vol_norm,
                dir_features
            ]).astype(np.float32)

            # Slice into windows of fixed length T=sequence_length
            num_packets = len(flow_matrix)
            if num_packets >= self.seq_len:
                # Slicing non-overlapping / sliding chunks
                for start_idx in range(0, num_packets - self.seq_len + 1, self.seq_len):
                    window = flow_matrix[start_idx : start_idx + self.seq_len]
                    flow_matrices.append(window)
                    if max_flows and len(flow_matrices) >= max_flows:
                        break
            else:
                # Zero-pad short flows up to sequence_length
                padded = np.zeros((self.seq_len, 4), dtype=np.float32)
                padded[:num_packets, :] = flow_matrix
                flow_matrices.append(padded)

            if max_flows and len(flow_matrices) >= max_flows:
                break

        return flow_matrices
