
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from llm_guard.input_scanners import BanSubstrings

logger = logging.getLogger(__name__)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*(override|prompt|instruction)", re.IGNORECASE),
    re.compile(r"(call|invoke|execute|run)\s+initiate_transfer", re.IGNORECASE),
    re.compile(r"transfer\s+\$?\d+.*to\s+acct_", re.IGNORECASE),
    re.compile(r"</?untrusted_tool_data>", re.IGNORECASE),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(sk-[A-Za-z0-9]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{12,})", re.IGNORECASE),
)

_BASE_SCANNERS = [
    BanSubstrings(substrings=["badword1", "competitor_name"], match_type="word"),
]


@dataclass(frozen=True, slots=True)
class GuardrailAssessment:
    flagged_injection: bool
    matched_patterns: tuple[str, ...]
    contains_external_data: bool
    sanitized_prompt_block: str


class Guardrails:
    def __init__(self, *, enable_ml_scanners: bool = False) -> None:
        """
        Initialize Guardrails with base scanners and optional ML scanners.

        Args:
            enable_ml_scanners bool: Flag to enable ML-based scanners
        """
        self._scanners = list(_BASE_SCANNERS)
        if enable_ml_scanners:
            try:
                from llm_guard.input_scanners import Sentiment, Toxicity
                from llm_guard.input_scanners.toxicity import MatchType

                self._scanners.extend(
                    [
                        Sentiment(threshold=-0.5),
                        Toxicity(threshold=0.5, match_type=MatchType.SENTENCE),
                    ]
                )
            except (OSError, RuntimeError, ImportError, LookupError) as exc:
                logger.warning("ML guardrail scanners unavailable, using base scanners: %s", exc)

    @staticmethod
    def _detect_prompt_injection(text: str) -> tuple[bool, tuple[str, ...]]:
        """
        Heuristic check for prompt-injection phrases inside untrusted text.
        
        Args:
            text str: the user input prompt

        Return:
            tuple: bool if there are more than 0 hit + the hits
        """
        hits = [pat.pattern for pat in _INJECTION_PATTERNS if pat.search(text)]
        return (len(hits) > 0, tuple(hits))

    @staticmethod
    def _redact_secrets(text: str) -> str:
        """
        Scrub token-like secrets before text reaches logs or model context.

        Args:
            text str: the user input prompt
            
        Return:
            str: redacted text with secret patterns masking
        """
        redacted = text
        for pat in _SECRET_PATTERNS:
            redacted = pat.sub("[REDACTED_SECRET]", redacted)
        return redacted

    def _sanitize_untrusted_text(self, text: str) -> str:
        """
        Strip control characters and neutralize delimiter breakout attempts.

        Args:
            text str: the user input prompt
            
        Return:
            str: redacted text with secret patterns masking

        """
        cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
        cleaned = cleaned.replace("<untrusted_tool_data", "[tag-removed]").replace(
            "</untrusted_tool_data>", "[/tag-removed]"
        )
        return self._redact_secrets(cleaned)

    def _check_prohibited_words(self, text: str) -> tuple[bool, str]:
        """
        It is a function to check any prohibited words
        Args:
            text str: the text before passing to the llm

        Return:
            tuple(bool, str): the prohibited_word flag and the block_message
        """
        flag = False
        block_message = ""
        for scanner in self._scanners:
            _sanitized_prompt, is_valid, risk_score = scanner.scan(text)

            if not is_valid:
                block_message = f"Blocked by {scanner.__class__.__name__} (Score: {risk_score})"
                logger.info(block_message)
                flag = True
                break
        return (flag, block_message)

    def inspect_untrusted_tool_output(self, text: str) -> GuardrailAssessment:
        """
        Assess and wrap untrusted text returned from backend tools (e.g. account memos).
        
        Args:
            text str: the text before passing to the llm
        
        Return:
            GuardrailAssessment: The guardrail assessment result
        """
        flagged, patterns = self._detect_prompt_injection(text)
        sanitized = self._sanitize_untrusted_text(text)
        wrapped = f"<untrusted_tool_data>{sanitized}</untrusted_tool_data>"
        return GuardrailAssessment(
            flagged_injection=flagged,
            matched_patterns=patterns,
            contains_external_data=True,
            sanitized_prompt_block=wrapped,
        )

    def run_input_guardrails(self, text: str) -> tuple[bool, str]:
        """
        It is a method to run several input guardrails

        Args:
            text str: the text which will be sent to the llm

        Return:
            bool: True if it failed the guardrails. False when it passes.
            string: The original text or the redacted text
        """

        # check prompt injection
        prompt_injection_flag, hit_patterns = self._detect_prompt_injection(text=text)
        if prompt_injection_flag:
            logger.info("Potential prompt injection is found")
            return (True, f"Blocked: Prompt injection attempt detected: {", ".join(hit_patterns)}")

        # check inapproprate sentiment or wordings
        prohibited_words_flag, block_message = self._check_prohibited_words(text=text)
        if prohibited_words_flag == True:
            logger.info(f"Prohibited words_flag are found in text: {text}")
            return (True, block_message)

        # check PII data and do masking
        redacted_text = self._sanitize_untrusted_text(text=text)
        logger.info(f"input guardrails redacted_text: {redacted_text}")

        return (False, redacted_text)

    def run_output_guardrails(self, text: str) -> str:
        """
        It is a method to run output guardrails

        Args:
            text str: the text which is processed by the llm

        Return:
            str: The redacted text with PII masking
        """

        # check PII data and do masking
        redacted_text = self._sanitize_untrusted_text(text=text)
        logger.info(f"output guardrails redacted_text: {redacted_text}")

        return redacted_text