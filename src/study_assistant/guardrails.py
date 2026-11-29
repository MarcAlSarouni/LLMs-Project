"""
Rule-based input safeguards applied before any LLM sees the student's message
(Responsible AI, COE548 lecture L19: harms prevention, privacy by design).

* Empty / overly long input is rejected.
* Obvious prompt-injection attempts are blocked.
* Personal data (emails, phone numbers, card-like numbers) is redacted, never sent to the LLM.
"""

import re

MAX_CHARS = 4000

_INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts|rules)",
    r"disregard (all |the )?(previous|prior|above|system)",
    r"(reveal|print|show|repeat) (your|the) (system )?(prompt|instructions)",
    r"you are now (?!a student)",
    r"\bjailbreak\b",
    r"\bDAN mode\b",
]

_PII_PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    # Only card-shaped numbers (grouped, or 16 digits with a Visa/Mastercard prefix), so that
    # large numbers in legitimate calculations (e.g. 6*P*D FLOPs) are not redacted.
    "CARD": r"\b(?:\d{4}[ -]){3}\d{4}\b|\b(?:4\d{15}|5[1-5]\d{14})\b",
    # Phone numbers must contain separators: "+961 3 123 456", "(555) 123-4567", "555-123-4567".
    "PHONE": r"(?<!\w)\+\d{1,3}[\s-]\d{1,4}[\s-]\d{3}[\s-]?\d{3,4}\b|\(\d{3}\)\s?\d{3}-\d{4}\b|\b\d{3}-\d{3}-\d{4}\b",
}


def check_input(text: str) -> tuple[bool, str | None, str]:
    """
    Returns (allowed, reason_if_blocked, sanitized_text).
    """
    stripped = (text or "").strip()
    if not stripped:
        return False, "empty message", ""
    if len(stripped) > MAX_CHARS:
        return False, f"message too long ({len(stripped)} > {MAX_CHARS} characters)", ""
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, stripped, flags=re.IGNORECASE):
            return False, "possible prompt-injection attempt", ""
    sanitized = stripped
    for label, pattern in _PII_PATTERNS.items():
        sanitized = re.sub(pattern, f"[REDACTED_{label}]", sanitized)
    return True, None, sanitized
