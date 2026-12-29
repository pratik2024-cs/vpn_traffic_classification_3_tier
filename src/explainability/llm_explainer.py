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
from typing import Dict, Any, Optional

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

    def _build_grounded_prompt(self, v: Dict[str, Any]) -> str:
        """Constructs an unambiguous, factually grounded prompt from verdict metadata."""
        meta = v.get("flow_metadata", {})
        src_str = f"{meta.get('src_ip', 'unknown')}:{meta.get('src_port', 0)}"
        dst_str = f"{meta.get('dst_ip', 'unknown')}:{meta.get('dst_port', 0)}"
        proto = meta.get("proto", "IP")

        t1 = v.get("tier1_rule_based", {})
        port_eval = t1.get("port_evaluation", {})

        t2 = v.get("tier2_heuristic_based", {})
        entropy_eval = t2.get("entropy_evaluation", {})

        app_eval = v.get("application_evaluation", {})
        dominant_app = app_eval.get("dominant_application", "Unknown")
        app_conf = app_eval.get("confidence_percent", 0.0)

        prompt = (
            f"Report: Network traffic between {src_str} and {dst_str} ({proto}) on port {port_eval.get('matched_port', 0)} "
            f"({port_eval.get('service', 'Standard Protocol')}) is classified as {v.get('final_verdict', 'UNKNOWN')} "
            f"via execution path {v.get('execution_path', 'TIERED')}. "
            f"Shannon payload entropy is {entropy_eval.get('avg_payload_entropy', 0.0)} bits/byte. "
            f"InceptionTime time-series deep learning identified the application as '{dominant_app}' with {app_conf:.1f}% confidence. "
            f"Summarize this clearly in 2 concise sentences:"
        )
        return prompt

    def _generate_technical_breakdown(self, v: Dict[str, Any]) -> str:
        """Generates detailed technical and mathematical breakdown."""
        t1 = v.get("tier1_rule_based", {})
        port = t1.get("port_evaluation", {})
        opcode = t1.get("opcode_evaluation", {})
        t2 = v.get("tier2_heuristic_based", {})
        entropy = t2.get("entropy_evaluation", {})
        handshake = t2.get("handshake_evaluation", {})
        ack = t2.get("ack_evaluation", {})
        mtu = t2.get("mtu_evaluation", {})
        ja4 = t2.get("ja4_evaluation", {})
        app = v.get("application_evaluation", {})
        dominant_app = app.get("dominant_application", "Unknown")
        app_conf = app.get("confidence_percent", 0.0)
        window_cnt = app.get("window_count", 0)
        top_feats = app.get("top_features", [])

        rule_rationale = (
            f"Under deterministic Tier 1 inspection, transport port `{port.get('matched_port', 0)}/{port.get('transport', 'IP')}` "
            f"was mapped to `{port.get('service', 'Standard Protocol')}` "
            f"(RFC/Standard: `{port.get('rfc_standard', 'Standard Specification')}`, Exclusive Rule: `{port.get('is_exclusive', False)}`). "
            f"Opcode evaluation noted: {opcode.get('reason', 'N/A')}."
        )

        heuristic_rationale = (
            f"Tier 2 behavioral profiling measured Shannon Payload Entropy at `H = {entropy.get('avg_payload_entropy', 0.0)} bits/byte` "
            f"({entropy.get('likelihood_status', 'Statistical Evaluation')}), with Top-1 packet size dominance of "
            f"`{entropy.get('top1_dominance_pct', 0.0)}%` concentrated at `{entropy.get('top1_dominant_size', 0)} bytes`. "
            f"Handshake gating evaluated initial capture as `{handshake.get('is_initial_connection', False)}` (Prob: {handshake.get('vpn_probability', 0.5)*100:.0f}%), "
            f"ACK encapsulation probability as `{ack.get('vpn_probability', 0.5)*100:.0f}%`, and JA4 fingerprint lookup as `{ja4.get('application_label') or 'Unmatched'}`. "
            f"Combined heuristic analysis established an aggregate VPN likelihood of `{t2.get('vpn_probability_pct', 50.0):.1f}%` "
            f"(noting that heuristics provide probabilistic non-guarantees and refrain from jumping to conclusions)."
        )

        feature_lines = []
        for f in top_feats[:5]:
            feature_lines.append(f"- **`{f['feature']}`**: {f['importance_percent']:.2f}% relative attribution")
        feats_formatted = "\n".join(feature_lines) if feature_lines else "- *Standard temporal burst dynamics.*"

        app_rationale = (
            f"Within the traffic stream, InceptionTime 1D CNN time-series inference evaluated 43 Table III statistical features "
            f"across {window_cnt} sliding windows (m = 60s), classifying the underlying application as **`{dominant_app}`** "
            f"with **`{app_conf:.1f}% confidence`**.\n\n"
            f"**Key Contributing 1D-CAM Features:**\n{feats_formatted}\n\n"
            f"These temporal features reflect the empirical transport signature of the stream—capturing downlink/uplink packet "
            f"size distributions and inter-arrival timing dynamics."
        )

        return f"### Technical Protocol Analysis\n{rule_rationale}\n\n{heuristic_rationale}\n\n### Application Attribution & Explainability\n{app_rationale}"

    def _generate_deterministic_fallback(self, v: Dict[str, Any]) -> str:
        """
        Deterministic, grounded natural language generator matching the exact
        executive format, used when LLM weights are offline or initializing.
        """
        final_verdict = v.get("final_verdict", "UNKNOWN")
        path = v.get("execution_path", "UNKNOWN")

        if final_verdict == "VPN":
            exec_summary = (
                f"The target network stream has been definitively classified as **VPN Traffic** "
                f"operating via execution path `{path}`."
            )
        else:
            exec_summary = (
                f"The target network stream has been definitively classified as **Native Non-VPN Traffic** "
                f"operating via execution path `{path}`."
            )

        tech_breakdown = self._generate_technical_breakdown(v)
        return f"{exec_summary}\n\n{tech_breakdown}"

    def generate_explanation(self, verdict_data: Dict[str, Any], max_new_tokens: int = 150) -> str:
        """
        Generates a natural language assessment from the classification verdict dictionary.
        Uses local SmolLM2-135M-Instruct inference on CPU, synthesized with rigorous technical metrics.
        """
        if not self._ensure_model_loaded():
            return self._generate_deterministic_fallback(verdict_data)

        try:
            import torch

            prompt = self._build_grounded_prompt(verdict_data)
            messages = [
                {"role": "system", "content": "You are a network telemetry reporter. Summarize traffic classification results in 2 factual sentences."},
                {"role": "user", "content": prompt}
            ]

            text_input = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer([text_input], return_tensors="pt").to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            if len(response) >= 20:
                # If generation ends mid-sentence, trim cleanly to last period
                if "." in response:
                    last_period = response.rfind(".")
                    response = response[:last_period + 1].strip()
                tech_details = self._generate_technical_breakdown(verdict_data)
                return f"**Executive Takeaway (SmolLM2-135M):** {response}\n\n{tech_details}"

            return self._generate_deterministic_fallback(verdict_data)

        except Exception as e:
            print(f"[!] Warning: LLM generation error ({e}). Using deterministic fallback.")
            return self._generate_deterministic_fallback(verdict_data)
