# This is Rule based + Heularstic model checkout
"""
Port and Protocol Rule Detector
Location: src/rules/port_detector.py

Identifies VPN services based on IANA/RFC registered port numbers,
transport protocols, and handles the Port 443 Shared/Ambiguous loophole.
"""

from typing import Dict, Any, Optional

# Port Categorization based on IANA / RFC Specifications
EXCLUSIVE_VPN_PORTS = {
    (1194, "UDP"): {
        "service": "OpenVPN (Default)",
        "rfc_standard": "IANA Service Name 'openvpn' (2005)",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (1194, "TCP"): {
        "service": "OpenVPN (TCP)",
        "rfc_standard": "IANA Service Name 'openvpn' (2005)",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (51820, "UDP"): {
        "service": "WireGuard",
        "rfc_standard": "RFC 9438 / Linux 5.6 In-Tree (2020)",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (1723, "TCP"): {
        "service": "PPTP Control Channel",
        "rfc_standard": "RFC 2637 (1999) + GRE Protocol 47",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (500, "UDP"): {
        "service": "IPsec IKEv1/IKEv2",
        "rfc_standard": "RFC 2409 / RFC 7296 (isakmp)",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (4500, "UDP"): {
        "service": "IPsec NAT-Traversal",
        "rfc_standard": "RFC 3948 (ipsec-nat-t)",
        "confidence": "HIGH",
        "is_exclusive": True
    },
    (1701, "UDP"): {
        "service": "L2TP",
        "rfc_standard": "RFC 2661 / RFC 3931",
        "confidence": "HIGH",
        "is_exclusive": True
    }
}

SHARED_AMBIGUOUS_PORTS = {
    (443, "TCP"): {
        "service": "HTTPS / OpenVPN Stealth / SSTP / SoftEther",
        "rfc_standard": "RFC 8446 (TLS) / MS-SSTP",
        "confidence": "AMBIGUOUS",
        "is_exclusive": False,
        "note": "Shared port. Requires payload opcode or JA4 verification; cannot trigger VPN alone."
    },
    (443, "UDP"): {
        "service": "QUIC / HTTP3 / DTLS Cisco AnyConnect",
        "rfc_standard": "RFC 9000 (QUIC)",
        "confidence": "AMBIGUOUS",
        "is_exclusive": False,
        "note": "Shared port. Requires payload verification."
    }
}

STANDARD_NON_VPN_PORTS = {
    (80, "TCP"): "HTTP Web Traffic",
    (8080, "TCP"): "HTTP Alternate",
    (53, "UDP"): "DNS Query",
    (53, "TCP"): "DNS Zone Transfer",
    (22, "TCP"): "SSH",
    (21, "TCP"): "FTP",
    (25, "TCP"): "SMTP"
}


class PortRuleDetector:
    """
    Evaluates packet or flow transport ports against authoritative VPN port mappings.
    Enforces the rule that Shared/Ambiguous ports (e.g. 443) cannot trigger a standalone VPN verdict.
    """

    def __init__(self):
        self.exclusive_ports = EXCLUSIVE_VPN_PORTS
        self.shared_ports = SHARED_AMBIGUOUS_PORTS
        self.non_vpn_ports = STANDARD_NON_VPN_PORTS

    def evaluate_ports(self, sport: int, dport: int, proto: str) -> Dict[str, Any]:
        """
        Evaluates source and destination port for VPN signatures.
        
        Args:
            sport: Source port (int)
            dport: Destination port (int)
            proto: 'TCP' or 'UDP' (upper-case str)
            
        Returns:
            dict containing evaluation result, candidate service, and confidence.
        """
        proto_clean = str(proto).upper().strip()
        
        # Check both destination and source port
        for port in (dport, sport):
            key = (int(port), proto_clean)
            
            # 1. Exclusive VPN Match (High Confidence)
            if key in self.exclusive_ports:
                meta = self.exclusive_ports[key]
                return {
                    "matched": True,
                    "verdict": "VPN",
                    "matched_port": port,
                    "transport": proto_clean,
                    "service": meta["service"],
                    "rfc_standard": meta["rfc_standard"],
                    "confidence": "HIGH",
                    "is_exclusive": True,
                    "explanation": f"Matched IANA registered exclusive VPN port {port}/{proto_clean} ({meta['service']})."
                }

            # 2. Shared / Ambiguous Port Match (Requires Payload / TLS confirmation)
            if key in self.shared_ports:
                meta = self.shared_ports[key]
                return {
                    "matched": False,
                    "verdict": "AMBIGUOUS",
                    "matched_port": port,
                    "transport": proto_clean,
                    "service": meta["service"],
                    "rfc_standard": meta["rfc_standard"],
                    "confidence": "LOW",
                    "is_exclusive": False,
                    "explanation": f"Port {port}/{proto_clean} is shared (HTTPS/VPN Masquerading). Cannot classify as VPN on port alone."
                }

            # 3. Known Plaintext Non-VPN Match
            if key in self.non_vpn_ports:
                service_name = self.non_vpn_ports[key]
                return {
                    "matched": False,
                    "verdict": "NON_VPN",
                    "matched_port": port,
                    "transport": proto_clean,
                    "service": service_name,
                    "rfc_standard": "Standard Non-VPN Service",
                    "confidence": "MEDIUM",
                    "is_exclusive": False,
                    "explanation": f"Matched standard non-VPN port {port}/{proto_clean} ({service_name})."
                }

        # Default: Unknown / Ephemeral Port
        return {
            "matched": False,
            "verdict": "UNCLASSIFIED",
            "matched_port": dport,
            "transport": proto_clean,
            "service": "Dynamic / Unassigned",
            "rfc_standard": "Dynamic Private Ports",
            "confidence": "NONE",
            "is_exclusive": False,
            "explanation": f"Ports {sport} -> {dport} ({proto_clean}) do not match static VPN port registrations."
        }

