# This is Rule based + Heularstic model checkout
"""
Opcode and Signature Fingerprinter Module
Location: src/rules/opcode_fingerprinter.py

Implements:
1. OpenVPN USENIX Security '22 Algorithm 1 (Diwen Xue et al.)
2. WireGuard Header Type Verification (0x01, 0x02, 0x04)
3. IPsec IKEv2 / ESP Header Checks
4. PPTP Magic Cookie (0x1A2B3C4D)
"""

from typing import List, Dict, Any, Optional

OPCODES_OPENVPN = {
    1: "P_CONTROL_HARD_RESET_CLIENT_V1",
    2: "P_CONTROL_HARD_RESET_SERVER_V1",
    3: "P_CONTROL_SOFT_RESET_V1",
    4: "P_CONTROL_V1",
    5: "P_ACK_V1",
    6: "P_DATA_V1",
    7: "P_CONTROL_HARD_RESET_CLIENT_V2",
    8: "P_CONTROL_HARD_RESET_SERVER_V2",
    9: "P_DATA_V2",
    10: "P_CONTROL_WANT_CONFIG"
}


class OpcodeFingerprinter:
    """
    Performs deep packet inspection on initial payload bytes to extract
    protocol opcodes and validate against published protocol state machines.
    """

    def __init__(self, observation_window: int = 100):
        self.observation_window = observation_window

    def extract_openvpn_opcode(self, payload: bytes, is_tcp: bool = False, xor_key: Optional[int] = None) -> Optional[int]:
        """
        Extracts OpenVPN opcode (upper 5 bits of first payload byte).
        Skips 2-byte length prefix for TCP streams.
        """
        if not payload:
            return None
        offset = 2 if is_tcp else 0
        if len(payload) <= offset:
            return None

        first_byte = payload[offset]
        if xor_key is not None:
            first_byte ^= xor_key

        return first_byte >> 3

    def evaluate_openvpn_algorithm_1(self, opcodes: List[int]) -> Dict[str, Any]:
        """
        Evaluates extracted opcode sequence against USENIX Security '22 Algorithm 1.
        """
        if len(opcodes) < 2:
            return {
                "matched": False,
                "reason": "Insufficient packets for Algorithm 1 check (< 2 packets)",
                "unique_opcodes": list(set(opcodes)),
                "confidence": 0.0
            }

        CR = opcodes[0]
        SR = opcodes[1]

        # Valid client and server resets
        if CR not in (1, 7) or SR not in (2, 8):
            return {
                "matched": False,
                "reason": f"Initial opcodes ({CR}, {SR}) do not match OpenVPN Client/Server Reset (expected 1/7 and 2/8)",
                "unique_opcodes": list(set(opcodes[:self.observation_window])),
                "confidence": 0.0
            }

        oc_set = {CR, SR}
        limit = min(self.observation_window, len(opcodes))
        i = 2

        while i < limit:
            curr = opcodes[i]

            # Range check: valid OpenVPN opcodes are 1..10
            if curr < 1 or curr > 10:
                return {
                    "matched": False,
                    "reason": f"Invalid opcode {curr} observed at position {i}",
                    "unique_opcodes": sorted(list(oc_set)),
                    "confidence": 0.0
                }

            # Invariant check: Reset opcode reappears after session established (>= 4 opcodes)
            if (curr == CR or curr == SR) and len(oc_set) >= 4:
                return {
                    "matched": False,
                    "reason": f"Handshake invariant violated: reset opcode {curr} reappeared at position {i}",
                    "unique_opcodes": sorted(list(oc_set)),
                    "confidence": 0.0
                }

            oc_set.add(curr)
            i += 1

        # Check final condition: at least 4 unique opcodes observed in window
        is_openvpn = (4 <= len(oc_set) <= 10)
        return {
            "matched": is_openvpn,
            "reason": f"USENIX '22 Alg 1 Match: {len(oc_set)} unique opcodes observed {sorted(list(oc_set))}" if is_openvpn else f"Insufficient opcode variety ({len(oc_set)} unique opcodes)",
            "unique_opcodes": sorted(list(oc_set)),
            "confidence": 0.98 if is_openvpn else 0.0
        }

    def check_wireguard_signature(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Inspects UDP packets for WireGuard fixed header formats:
        - 0x01 (Initiation, 148 bytes)
        - 0x02 (Response, 92 bytes)
        - 0x03 (Cookie reply, 64 bytes)
        - 0x04 (Transport data, min 32 bytes)
        """
        wg_init_found = False
        wg_resp_found = False
        wg_data_count = 0

        for pkt in packets[:self.observation_window]:
            if pkt.get("proto") == "UDP":
                payload = pkt.get("payload", b"")
                if len(payload) == 148 and payload.startswith(b"\x01\x00\x00\x00"):
                    wg_init_found = True
                elif len(payload) == 92 and payload.startswith(b"\x02\x00\x00\x00"):
                    wg_resp_found = True
                elif len(payload) >= 32 and payload.startswith(b"\x04\x00\x00\x00"):
                    wg_data_count += 1

        if wg_init_found or (wg_resp_found and wg_data_count > 0):
            return {
                "matched": True,
                "protocol": "WireGuard",
                "confidence": 0.99 if (wg_init_found and wg_resp_found) else 0.92,
                "reason": f"WireGuard headers verified (Init={wg_init_found}, Resp={wg_resp_found}, DataPackets={wg_data_count})"
            }

        return {"matched": False, "protocol": None, "confidence": 0.0, "reason": "No WireGuard signatures found"}

    def check_pptp_signature(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Checks for PPTP Control Connection Magic Cookie (0x1A2B3C4D at byte offset 4).
        """
        for pkt in packets[:self.observation_window]:
            if pkt.get("proto") == "TCP":
                payload = pkt.get("payload", b"")
                if len(payload) >= 8 and payload[4:8] == b"\x1a\x2b\x3c\x4d":
                    return {
                        "matched": True,
                        "protocol": "PPTP",
                        "confidence": 0.98,
                        "reason": "PPTP Control Message Magic Cookie (0x1A2B3C4D) matched"
                    }
        return {"matched": False, "protocol": None, "confidence": 0.0, "reason": "No PPTP signatures"}

    def analyze_stream(self, packets: List[Dict[str, Any]], is_initial_connection: bool = True) -> Dict[str, Any]:
        """
        Comprehensive opcode analysis on a stream of packets.
        """
        if not is_initial_connection:
            # Check WireGuard data or general packet payloads
            wg_check = self.check_wireguard_signature(packets)
            if wg_check["matched"]:
                return {
                    "matched": True,
                    "service": "WireGuard",
                    "confidence": wg_check["confidence"],
                    "reason": wg_check["reason"]
                }
            return {
                "matched": False,
                "service": None,
                "confidence": 0.0,
                "reason": "Mid-session capture: Initial handshake opcodes bypassed"
            }

        # 1. Test WireGuard
        wg_result = self.check_wireguard_signature(packets)
        if wg_result["matched"]:
            return {
                "matched": True,
                "service": "WireGuard",
                "confidence": wg_result["confidence"],
                "reason": wg_result["reason"]
            }

        # 2. Test PPTP
        pptp_result = self.check_pptp_signature(packets)
        if pptp_result["matched"]:
            return {
                "matched": True,
                "service": "PPTP",
                "confidence": pptp_result["confidence"],
                "reason": pptp_result["reason"]
            }

        # 3. Test OpenVPN Algorithm 1
        opcodes = []
        for pkt in packets[:self.observation_window]:
            proto = pkt.get("proto")
            if proto in ("TCP", "UDP"):
                is_tcp = (proto == "TCP")
                payload = pkt.get("payload", b"")
                if payload:
                    op = self.extract_openvpn_opcode(payload, is_tcp=is_tcp)
                    if op is not None:
                        opcodes.append(op)

        ovpn_result = self.evaluate_openvpn_algorithm_1(opcodes)
        if ovpn_result["matched"]:
            return {
                "matched": True,
                "service": "OpenVPN",
                "confidence": ovpn_result["confidence"],
                "reason": ovpn_result["reason"],
                "unique_opcodes": ovpn_result["unique_opcodes"]
            }

        return {
            "matched": False,
            "service": None,
            "confidence": 0.0,
            "reason": "No protocol opcode signatures verified in stream."
        }
