"""
PCAP Dataset Inspector & Inventory Auditor
Location: src/data/pcap_inspector.py

Author: Center for Artificial Intelligence and Robotics (CAIR) Internship Reproduction
Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)
Dataset: Zenodo record 13301379 (Kotak et al., BGU)
"""

import os
import glob
from pathlib import Path
from typing import Dict, List, Any
import json
import pandas as pd


# Category Taxonomy mapped according to the research paper & application functions
APPLICATION_CATEGORY_MAPPING = {
    # Video Streaming
    "Youtube": "Streaming",
    "Netflix": "Streaming",
    "Vimeo": "Streaming",
    
    # Video Conferencing / VoIP
    "GoogleMeets": "VoIP_VideoConf",
    "Zoom": "VoIP_VideoConf",
    "Microsoft_teams": "VoIP_VideoConf",
    "MicrosoftTeams": "VoIP_VideoConf",
    "Skype_video": "VoIP_VideoConf",
    
    # Interactive Chat / Instant Messaging
    "Facebook": "Chat",
    "GoogleHangouts": "Chat",
    "Skype_chat": "Chat",
    "Telegram_chat": "Chat",
    "Whatsapp_chat": "Chat",
    
    # Cloud Storage / File Transfer
    "Dropbox": "FileTransfer",
    "Gdrive": "FileTransfer",
    "Skype_files": "FileTransfer",
    "Telegram_files": "FileTransfer",
    "Whatsapp_files": "FileTransfer",
}


def scan_dataset(dataset_root: str) -> pd.DataFrame:
    """
    Recursively scans the raw dataset directory and builds a comprehensive manifest
    of all PCAP/PCAPNG files, labels, file sizes, and geographic sources.
    """
    root_path = Path(dataset_root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root directory does not exist: {dataset_root}")

    records = []
    pcap_files = list(root_path.glob("**/*.pcap*"))
    
    for file_path in pcap_files:
        # Relative path components: e.g. Canada / VPN / Dropbox_VPN_1.5hr_Canada_anon.pcapng
        rel_path = file_path.relative_to(root_path)
        parts = rel_path.parts
        
        country = parts[0] if len(parts) > 0 else "Unknown"
        vpn_status = parts[1] if len(parts) > 1 else "Unknown"
        filename = file_path.name
        
        # Parse canonical application name from filename
        # Filenames typically look like: "Youtube_VPN_1.5hr_England_anon.pcapng" or "Skype_chat_NONVPN_..."
        app_name = "Unknown"
        for known_app in sorted(APPLICATION_CATEGORY_MAPPING.keys(), key=len, reverse=True):
            # Case insensitive check
            if filename.lower().startswith(known_app.lower()):
                app_name = known_app
                break
        
        # Normalize naming for Microsoft teams
        if app_name == "MicrosoftTeams":
            app_name = "Microsoft_teams"
            
        category = APPLICATION_CATEGORY_MAPPING.get(app_name, "Other")
        
        is_vpn = (vpn_status.upper() == "VPN") or ("_VPN_" in filename.upper())
        vpn_label = "VPN" if is_vpn else "Non_VPN"
        
        size_bytes = file_path.stat().st_size
        size_mb = round(size_bytes / (1024 * 1024), 2)
        
        records.append({
            "filename": filename,
            "filepath": str(file_path),
            "country": country,
            "vpn_label": vpn_label,
            "application": app_name,
            "category": category,
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "extension": file_path.suffix.lower()
        })
        
    df = pd.DataFrame(records)
    return df


def generate_inventory_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates structured statistics and validation checks for the dataset."""
    total_files = len(df)
    total_size_gb = round(df["size_bytes"].sum() / (1024**3), 2)
    
    summary = {
        "total_files": total_files,
        "total_size_gb": total_size_gb,
        "countries": df["country"].value_counts().to_dict(),
        "vpn_distribution": df["vpn_label"].value_counts().to_dict(),
        "categories": df["category"].value_counts().to_dict(),
        "applications": df["application"].value_counts().to_dict(),
        "unmatched_apps": df[df["application"] == "Unknown"]["filename"].tolist()
    }
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Scan and inspect PCAP dataset")
    parser.add_argument("--data-dir", type=str, default=r"C:\Users\anilh\project\time_series\data\raw\Dataset")
    parser.add_argument("--out-csv", type=str, default="dataset_inventory.csv")
    args = parser.parse_args()
    
    df = scan_dataset(args.data_dir)
    df.to_csv(args.out_csv, index=False)
    report = generate_inventory_report(df)
    print(json.dumps(report, indent=2))
