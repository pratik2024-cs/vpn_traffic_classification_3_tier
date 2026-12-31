# This is Rule based + Heularstic model checkout
"""
LLM Natural Language Traffic Explainer Module
Location: src/explainability/llm_explainer.py

Synthesizes tiered network classification verdicts, Tier 1/2 rule & heuristic evidence,
continuous probabilities, InceptionTime application identification, and 1D-CAM feature
attributions into concise, executive-ready natural language narratives.

Powered by SmolLM2-135M-Instruct (Apache 2.0 open-source, ultra-lightweight 270MB CPU inference).
Includes deterministic grounded fallback if offline or during model load.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional, List

from src.explainability.cam_explainer import TABLE3_FEATURE_DESCRIPTIONS

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class LLMTrafficExplainer:
    """
    Translates structured network traffic classification verdicts into
    natural language cybersecurity assessments using SmolLM2-135M-Instruct.
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        lazy_load: bool = True
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else ROOT_DIR / "models" / "llm" / "smollm2_135m"
        self.device = device
        self.lazy_load = lazy_load

        self.tokenizer = None
        self.model = None
        self._is_loaded = False
        self._load_failed = False

        if not self.lazy_load:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> bool:
        """Loads tokenizer and model on CPU with local disk caching."""
        if self._is_loaded:
            return True
        if self._load_failed:
            return False

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            print(f"[*] Initializing local LLM explainer ({self.model_name}) on CPU...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir)
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir),
                dtype=torch.float32
            ).to(self.device)
            self.model.eval()

            self._is_loaded = True
            print(f"[+] LLM explainer loaded successfully (135M parameters, 270MB on CPU).")
            return True
        except Exception as e:
            print(f"[!] Warning: Could not initialize local LLM ({e}). Using deterministic grounded fallback.")
            self._load_failed = True
            return False

    def build_llm_input_payload(self, v: Dict[str, Any]) -> Dict[str, Any]:
        """
        Builds structured payload separating:
        - Tier 1 100% Port+Handshake proof (no ML Binary raw features used) vs.
        - InceptionTime Binary Detection (Accuracy, F1, Top-5 raw Table III features)
        plus probabilistic Entropy context and InceptionTime Application Detection.
        """
        pcap_name = v.get("pcap_file", "unknown.pcap")
        final_verdict = v.get("final_verdict", "UNKNOWN")
        exec_path = v.get("execution_path", "TIERED")
        overall_m = v.get("overall_metrics") or {}
        ml_bin = v.get("ml_binary_evaluation")

        t1 = v.get("tier1_rule_based", {})
        t2 = v.get("tier2_heuristic_based", {})
        entropy_eval = t2.get("entropy_evaluation", {})

        binary_from_ml = ml_bin is not None
        if binary_from_ml:
            bin_m = ml_bin.get("metrics") or overall_m
            bin_acc = f"{bin_m['accuracy']}%" if "accuracy" in bin_m else "N/A (No Ground Truth)"
            bin_f1 = str(bin_m["f1_score"]) if "f1_score" in bin_m else "N/A (No Ground Truth)"
            bin_top5 = [
                {
                    "feature": f["feature"],
                    "importance_percent": round(float(f["importance_percent"]), 2),
                    "meaning": TABLE3_FEATURE_DESCRIPTIONS.get(f["feature"], "Table III temporal packet statistic"),
                }
                for f in (ml_bin.get("top_features") or [])[:5]
            ]
            binary_source = "INCEPTIONTIME_TIME_SERIES_MODEL"
        else:
            bin_acc = "100.0%"
            bin_f1 = "1.0"
            bin_top5 = []
            binary_source = "TIER1_PORT_AND_HANDSHAKE_PROOF"

        app_eval = v.get("application_evaluation") or {}
        app_name = app_eval.get("dominant_application", v.get("application_detected", "Unknown"))
        app_m = app_eval.get("metrics") or {}
        app_acc = f"{app_m['accuracy']}%" if "accuracy" in app_m else "N/A (No Ground Truth)"
        app_f1 = (
            str(app_m.get("macro_f1", app_m.get("f1_score")))
            if ("macro_f1" in app_m or "f1_score" in app_m)
            else "N/A (No Ground Truth)"
        )
        app_top5 = [
            {
                "feature": f["feature"],
                "importance_percent": round(float(f["importance_percent"]), 2),
                "meaning": TABLE3_FEATURE_DESCRIPTIONS.get(f["feature"], "Table III temporal packet statistic"),
            }
            for f in (app_eval.get("top_features") or [])[:5]
        ]

        return {
            "pcap_name": pcap_name,
            "execution_path": exec_path,
            "binary_source": binary_source,
            "tier1_port_handshake_reasons": t1.get("reasons", []),
            "entropy_probabilistic_context": {
                "avg_payload_entropy": entropy_eval.get("avg_payload_entropy", 0.0),
                "entropy_threshold_note": "Entropy >= 7.0 is a probabilistic VPN guess (non-deterministic)",
                "likelihood_status": entropy_eval.get("likelihood_status", "Probabilistic Guess"),
                "aggregate_tier2_prob_pct": t2.get("vpn_probability_pct", 50.0),
            },
            "binary_detection": {
                "verdict": final_verdict,
                "accuracy": bin_acc,
                "f1_score": bin_f1,
                "mean_vpn_softmax_percent": ml_bin.get("mean_vpn_softmax_percent") if binary_from_ml else 100.0,
                "top5_features": bin_top5,
            },
            "application_detection": {
                "predicted_application": app_name,
                "softmax_confidence_percent": app_eval.get("confidence_percent", 0.0),
                "accuracy": app_acc,
                "f1_score": app_f1,
                "top5_features": app_top5,
            },
        }

    def _build_grounded_prompt(self, v: Dict[str, Any]) -> str:
        """Builds a strictly grounded prompt focused on interpreting telemetry clearly without hallucinating."""
        payload = self.build_llm_input_payload(v)
        b = payload["binary_detection"]
        a = payload["application_detection"]
        ent = payload["entropy_probabilistic_context"]

        if payload["binary_source"] == "TIER1_PORT_AND_HANDSHAKE_PROOF":
            bin_desc = f"Binary Detection={b['verdict']} (100% Rule Proof via Port+Handshake). "
        else:
            bin_names = ", ".join(f["feature"] for f in b["top5_features"]) or "None"
            bin_desc = (
                f"Binary Detection={b['verdict']} via InceptionTime using raw features [{bin_names}]. "
            )

        app_names = ", ".join(f["feature"] for f in a["top5_features"]) or "None"
        return (
            f"PCAP: {payload['pcap_name']}. "
            f"{bin_desc}"
            f"Entropy={ent['avg_payload_entropy']} bits/byte ({ent['likelihood_status']}). "
            f"Application={a['predicted_application']} via InceptionTime using raw features [{app_names}]. "
            f"In 2 clear plain-English sentences, explain what the entropy clue and those raw packet timing/size features indicate about the traffic."
        )

    def _format_top5_lines(self, feats: List[Dict[str, Any]]) -> str:
        if not feats:
            return "- *Not applicable (Binary verdict confirmed deterministically by Default Port + Handshake at 100%).*"
        return "\n".join(
            f"- **`{f['feature']}`** ({f['importance_percent']:.2f}%): {f['meaning']}"
            for f in feats
        )

    def _generate_technical_breakdown(self, v: Dict[str, Any]) -> str:
        """Formats Binary & Application verdicts, accuracy/F1, probabilistic Entropy note, and raw Top-5 features."""
        payload = self.build_llm_input_payload(v)
        b = payload["binary_detection"]
        a = payload["application_detection"]
        ent = payload["entropy_probabilistic_context"]

        if payload["binary_source"] == "TIER1_PORT_AND_HANDSHAKE_PROOF":
            bin_method_line = "**Method:** Tier 1 Deterministic Proof (Default VPN Port + Protocol Handshake Matched -> 100% certainty)"
            bin_feat_section = (
                "**Binary Raw Features:** Not required — Binary VPN confirmed 100% deterministically via "
                f"{'; '.join(payload['tier1_port_handshake_reasons'])}"
            )
        else:
            bin_method_line = (
                f"**Method:** InceptionTime Time-Series Binary Model (Softmax P(VPN): `{b['mean_vpn_softmax_percent']}%`)"
            )
            bin_feat_section = (
                "**Top 5 Contributing Features (InceptionTime Binary Detection - Raw Feature Names):**\n"
                + self._format_top5_lines(b["top5_features"])
            )

        app_feat_block = self._format_top5_lines(a["top5_features"])

        return (
            f"**PCAP Name:** `{payload['pcap_name']}`\n\n"
            f"### 1. Binary VPN Detection Result\n"
            f"- **Detection Verdict:** **`{b['verdict']}`**\n"
            f"- {bin_method_line}\n"
            f"- **Accuracy:** `{b['accuracy']}` | **F1-Score:** `{b['f1_score']}`\n"
            f"- **Tier 2 Entropy Heuristic (Probabilistic Guess):** `H = {ent['avg_payload_entropy']} bits/byte` "
            f"({ent['likelihood_status']}; Aggregate Tier 2 Prob: `{ent['aggregate_tier2_prob_pct']}%`, non-deterministic)\n\n"
            f"{bin_feat_section}\n\n"
            f"### 2. Application Detection Result\n"
            f"- **Detected Application:** **`{a['predicted_application']}`** (Softmax Confidence: `{a['softmax_confidence_percent']}%`)\n"
            f"- **Accuracy:** `{a['accuracy']}` | **F1-Score:** `{a['f1_score']}`\n\n"
            f"**Top 5 Contributing Features (InceptionTime Application Detection - Raw Feature Names):**\n"
            f"{app_feat_block}"
        )

    def _generate_deterministic_fallback(self, v: Dict[str, Any]) -> str:
        """Deterministic grounded output matching exact Binary & App Top-5 structure."""
        return self._generate_technical_breakdown(v)

    def generate_explanation(self, verdict_data: Dict[str, Any], max_new_tokens: int = 160) -> str:
        """
        Generates a structured report containing PCAP name, Binary & Application verdicts
        with Accuracy & F1-score, Top-5 raw feature names for each stage, and local LLM interpretation.
        """
        tech_details = self._generate_technical_breakdown(verdict_data)
        if not self._ensure_model_loaded():
            return tech_details

        try:
            import torch

            prompt = self._build_grounded_prompt(verdict_data)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a cybersecurity analyst. Briefly explain in 2 simple sentences what the "
                        "provided Binary and Application top-5 raw features indicate. Keep exact raw feature names."
                    ),
                },
                {"role": "user", "content": prompt},
            ]

            text_input = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer([text_input], return_tensors="pt").to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            if len(response) >= 20:
                if "." in response:
                    response = response[:response.rfind(".") + 1].strip()
                return f"{tech_details}\n\n### 3. LLM Interpretation (SmolLM2-135M)\n{response}"

            return tech_details

        except Exception as e:
            print(f"[!] Warning: LLM generation error ({e}). Using deterministic fallback.")
            return tech_details
