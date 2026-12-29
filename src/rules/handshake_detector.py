# This is Rule based + Heularstic model checkout
"""
Initial Connection & Handshake Detector
Location: src/rules/handshake_detector.py

Addresses Loophole #3 (Mid-Session PCAPs).
Verifies whether a packet capture begins at the initial handshake/connection setup.
Important: Handshake detection is a probabilistic indicator and does not guarantee
VPN or Non-VPN status (mid-session captures may simply miss the initial exchange).
"""

from typing import List, Dict, Any, Optional


class HandshakeDetector:
    """
    Inspects the lead packets of a flow to establish whether an initial
    handshake (TCP SYN, OpenVPN Reset, WireGuard Init, or IPsec IKE INIT) is captured.
    Outputs probabilistic evidence rather than an absolute binary guarantee.
    """

    def __init__(self, inspection_window: int = 15):
        self.inspection_window = inspection_window

    def inspect_packets(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Inspects the first N packets of a packet list to detect initial connection indicators.
        
        Args:
            packets: List of packet dictionaries with keys:
                     ['time', 'src_port', 'dst_port', 'proto', 'payload', 'tcp_flags']
            
        Returns:
            dict containing:
                - is_initial_connection: bool
                - handshake_type: str ("TCP_SYN", "OPENVPN_RESET", "WIREGUARD_INIT", "IPSEC_IKE", None)
                - packets_inspected: int
                - vpn_probability: Optional[float] (0.0 to 1.0)
                - guarantee_status: str
                - details: str
        """
        if not packets:
            return {
                "is_initial_connection": False,
                "handshake_type": None,
                "packets_inspected": 0,
                "vpn_probability": 0.50,
                "guarantee_status": "PROBABILISTIC_INDICATOR (Empty stream, non-guarantee)",
                "details": "Empty packet stream."
            }

        limit = min(self.inspection_window, len(packets))
        sub_packets = packets[:limit]

        # 1. Check for TCP SYN handshake (flag 0x02 set, 0x10 ACK not set)
        for i, pkt in enumerate(sub_packets):
            if pkt.get("proto") == "TCP":
                flags = pkt.get("tcp_flags", 0)
                if (flags & 0x02) and not (flags & 0x10):
                    return {
                        "is_initial_connection": True,
                        "handshake_type": "TCP_SYN",
                        "packets_inspected": i + 1,
                        "vpn_probability": 0.50,  # Generic transport handshake (neutral indicator)
                        "guarantee_status": "PROBABILISTIC_INDICATOR (Generic TCP SYN, non-guarantee)",
                        "details": f"Found TCP SYN packet at packet index #{i}. Generic TCP handshake detected."
                    }

        # 2. Check for OpenVPN Hard Reset (Opcode 1 or 7)
        for i, pkt in enumerate(sub_packets):
            payload = pkt.get("payload", b"")
            is_tcp = (pkt.get("proto") == "TCP")
            offset = 2 if is_tcp else 0
            if len(payload) > offset:
                opcode = payload[offset] >> 3
                # Opcode 1: V1 Reset Client, 7: V2 Reset Client, 8: V2 Reset Server
                if opcode in (1, 7, 8):
                    return {
                        "is_initial_connection": True,
                        "handshake_type": "OPENVPN_RESET",
                        "packets_inspected": i + 1,
                        "vpn_probability": 0.95,
                        "guarantee_status": "PROBABILISTIC_INDICATOR (OpenVPN Hard Reset detected, high likelihood)",
                        "details": f"Found OpenVPN Hard Reset Opcode ({opcode}) at packet index #{i}."
                    }

        # 3. Check for WireGuard Handshake Initiation (0x01 00 00 00, length 148B)
        for i, pkt in enumerate(sub_packets):
            if pkt.get("proto") == "UDP":
                payload = pkt.get("payload", b"")
                if len(payload) == 148 and payload.startswith(b"\x01\x00\x00\x00"):
                    return {
                        "is_initial_connection": True,
                        "handshake_type": "WIREGUARD_INIT",
                        "packets_inspected": i + 1,
                        "vpn_probability": 0.98,
                        "guarantee_status": "PROBABILISTIC_INDICATOR (WireGuard Init 148B detected, high likelihood)",
                        "details": f"Found WireGuard Handshake Initiation header (0x01, 148B) at packet index #{i}."
                    }
                if len(payload) == 92 and payload.startswith(b"\x02\x00\x00\x00"):
                    return {
                        "is_initial_connection": True,
                        "handshake_type": "WIREGUARD_RESP",
                        "packets_inspected": i + 1,
                        "vpn_probability": 0.98,
                        "guarantee_status": "PROBABILISTIC_INDICATOR (WireGuard Response 92B detected, high likelihood)",
                        "details": f"Found WireGuard Handshake Response header (0x02, 92B) at packet index #{i}."
                    }

        # 4. Check for IPsec IKEv2 Initiation (UDP 500/4500, Exchange Type 34 / 0x22)
        for i, pkt in enumerate(sub_packets):
            if pkt.get("proto") == "UDP":
                payload = pkt.get("payload", b"")
                if len(payload) >= 28:
                    if payload[17] == 0x20 and payload[18] in (0x22, 0x23):
                        return {
                            "is_initial_connection": True,
                            "handshake_type": "IPSEC_IKE",
                            "packets_inspected": i + 1,
                            "vpn_probability": 0.95,
                            "guarantee_status": "PROBABILISTIC_INDICATOR (IPsec IKEv2 Init exchange, high likelihood)",
                            "details": f"Found IPsec IKEv2 Init/Auth Exchange at packet index #{i}."
                        }

        # Mid-session capture: No initiation headers detected
        return {
            "is_initial_connection": False,
            "handshake_type": None,
            "packets_inspected": limit,
            "vpn_probability": 0.50,  # Neutral probability (does not prove Non-VPN)
            "guarantee_status": "PROBABILISTIC_INDICATOR (Mid-session capture, non-guarantee)",
            "details": "No initial connection or handshake headers detected in lead packets. Flow appears to be mid-session (probabilistic neutrality)."
        }
