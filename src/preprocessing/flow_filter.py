# This is Rule based + Heularstic model checkout
"""
Flow Filter and Raw Feature Extractor Module
Location: src/preprocessing/flow_filter.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Methodological Purpose:
1. Filters out background noise by isolating the single largest bidirectional flow (by total bytes)
   for each application capture. This ensures only the genuine VPN-tunneled application traffic is analyzed.
2. Extracts core packet attributes using TShark/dpkt:
   - timestamp (epoch seconds)
   - source IP address
   - destination IP address
   - source port
   - destination port
   - frame length (packet size in bytes)
   - packet direction (forward / outgoing = 1, backward / incoming = -1)
"""

import os
import subprocess
import ipaddress
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np


class FlowFilterExtractor:
    """
    Isolates the single largest flow from a PCAP/PCAPNG capture and extracts
    individual packet fields into a clean TSV/CSV raw feature file.
    """

    def __init__(self, tshark_bin: str = "tshark"):
        """
        Initializes the extractor with the system TShark binary path.
        """
        self.tshark_bin = tshark_bin

    def _is_private_internal_endpoint(self, ip_str: str, port_str: str) -> bool:
        """Determines if an endpoint is local docker/loopback internal IPC."""
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.is_loopback:
                return True
            # Docker default bridge ranges 172.17.0.0/16 to 172.31.0.0/16
            if ip.is_private and port_str in {"3000", "8080", "5000", "5900", "6080"}:
                return True
        except ValueError:
            pass
        return False

    def extract_largest_flow_tshark(
        self,
        pcap_path: str,
        output_tsv_path: Optional[str] = None,
        target_port: Optional[int] = None,
        prefer_vpn_tunnel: bool = True
    ) -> pd.DataFrame:
        """
        Extracts all packets from PCAP using TShark, identifies the single largest flow by byte volume,
        and returns a DataFrame containing only that primary flow.
        
        Args:
            pcap_path: Absolute path to the source PCAP or PCAPNG file.
            output_tsv_path: Optional path to save the resulting filtered raw packet data.
            target_port: Optional specific port (e.g. detected VPN port 1194 or 51820) to filter for.
            prefer_vpn_tunnel: Whether to prioritize VPN tunnel flows over internal Docker IPC.
            
        Returns:
            pd.DataFrame: Filtered packets containing columns:
                          ['timestamp', 'src_ip', 'dst_ip', 'src_port', 'dst_port', 'proto', 'packet_size', 'direction']
        """
        # Step 1: Run TShark to extract transport layer packets and core fields
        cmd = [
            self.tshark_bin,
            "-r", str(pcap_path),
            "-Y", "tcp or udp",
            "-T", "fields",
            "-e", "frame.time_epoch",
            "-e", "ip.src",
            "-e", "ip.dst",
            "-e", "tcp.srcport",
            "-e", "tcp.dstport",
            "-e", "udp.srcport",
            "-e", "udp.dstport",
            "-e", "ip.proto",
            "-e", "frame.len",
            "-E", "separator=\t",
            "-E", "header=y",
            "-E", "occurrence=f"
        ]

        try:
            # Stage 1: Execute TShark extraction process
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            raw_output = result.stdout
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"TShark execution failed on {pcap_path}: {e.stderr}")

        # Stage 2: Parse raw text table into structured DataFrame
        from io import StringIO
        df = pd.read_csv(StringIO(raw_output), sep="\t", dtype=str)
        if df.empty:
            print(f"[!] Warning: No TCP/UDP packets extracted from {pcap_path}")
            return pd.DataFrame()

        # Rename and clean columns
        df.rename(columns={
            "frame.time_epoch": "timestamp",
            "ip.src": "src_ip",
            "ip.dst": "dst_ip",
            "ip.proto": "proto",
            "frame.len": "packet_size"
        }, inplace=True)

        # Merge TCP and UDP ports
        df["src_port"] = df["tcp.srcport"].fillna(df["udp.srcport"]).fillna("0")
        df["dst_port"] = df["tcp.dstport"].fillna(df["udp.dstport"]).fillna("0")
        df.drop(columns=["tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport"], inplace=True)

        # Convert numeric fields
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["packet_size"] = pd.to_numeric(df["packet_size"], errors="coerce")
        df.dropna(subset=["timestamp", "packet_size"], inplace=True)
        df.sort_values(by="timestamp", inplace=True)

        # Stage 3: Identify flows and their total byte volume
        # We define a canonical bidirectional 5-tuple flow key:
        # FlowKey = (min(endpoint_A, endpoint_B), max(endpoint_A, endpoint_B), proto)
        flow_byte_sums = {}
        packet_flow_keys = []

        for _, row in df.iterrows():
            ep_a = (str(row["src_ip"]), str(row["src_port"]))
            ep_b = (str(row["dst_ip"]), str(row["dst_port"]))
            proto = str(row["proto"])
            
            if ep_a <= ep_b:
                canonical_key = (ep_a, ep_b, proto)
            else:
                canonical_key = (ep_b, ep_a, proto)
                
            packet_flow_keys.append(canonical_key)
            flow_byte_sums[canonical_key] = flow_byte_sums.get(canonical_key, 0) + row["packet_size"]

        if not flow_byte_sums:
            return pd.DataFrame()

        # Target port filtering or intelligent VPN flow prioritization
        selected_flow_key = None
        
        # Priority 1: User or Tier 1 explicitly specified target_port (e.g. 1194 or 51820)
        if target_port is not None:
            tp_str = str(target_port)
            matched_flows = {k: v for k, v in flow_byte_sums.items() if k[0][1] == tp_str or k[1][1] == tp_str}
            if matched_flows:
                selected_flow_key = max(matched_flows.items(), key=lambda x: x[1])[0]

        # Priority 2: Prefer VPN tunnel ports (1194, 51820, 1723, 500, 4500) over internal Docker IPC
        if selected_flow_key is None and prefer_vpn_tunnel:
            vpn_ports = {"1194", "51820", "1723", "500", "4500"}
            vpn_flows = {k: v for k, v in flow_byte_sums.items() if k[0][1] in vpn_ports or k[1][1] in vpn_ports}
            if vpn_flows:
                selected_flow_key = max(vpn_flows.items(), key=lambda x: x[1])[0]

        # Priority 3: Discard internal Docker inter-container IPC (e.g. 172.x.x.x:3000) if public WAN flow exists
        if selected_flow_key is None:
            wan_flows = {
                k: v for k, v in flow_byte_sums.items()
                if not (self._is_private_internal_endpoint(k[0][0], k[0][1]) and self._is_private_internal_endpoint(k[1][0], k[1][1]))
            }
            if wan_flows:
                selected_flow_key = max(wan_flows.items(), key=lambda x: x[1])[0]

        # Fallback: Largest flow overall
        if selected_flow_key is None:
            selected_flow_key = max(flow_byte_sums.items(), key=lambda x: x[1])[0]

        # Stage 4: Filter dataset to retain only packets belonging to this chosen flow
        df["flow_key"] = packet_flow_keys
        filtered_df = df[df["flow_key"] == selected_flow_key].copy()
        filtered_df.drop(columns=["flow_key"], inplace=True)

        # Stage 5: Determine packet direction
        # The initiator of the flow (first packet's source) is designated as Outgoing (+1 / Forward)
        # All incoming response packets from the opposite host are designated as Incoming (-1 / Backward)
        client_ip = filtered_df.iloc[0]["src_ip"]
        client_port = filtered_df.iloc[0]["src_port"]
        
        is_outgoing = (filtered_df["src_ip"] == client_ip) & (filtered_df["src_port"] == client_port)
        filtered_df["direction"] = np.where(is_outgoing, 1, -1)

        # Reset index
        filtered_df.reset_index(drop=True, inplace=True)

        # Stage 6: Optionally persist the raw feature file
        if output_tsv_path:
            out_file = Path(output_tsv_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            filtered_df.to_csv(out_file, sep="\t", index=False)

        return filtered_df
