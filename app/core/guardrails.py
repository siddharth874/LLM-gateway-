import re

# Order matters: secrets go first so their digits are not mistaken for phone numbers.
PATTERNS: dict[str, re.Pattern[str]] = {
    "SECRET": re.compile(r"\b(?:gsk_|sk-|gw-live-|AIza)[A-Za-z0-9_\-]{16,}"),
    "EMAIL": re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "PHONE": re.compile(r"(?<!\w)\+?\d(?:[\s().-]{0,2}\d){9,14}(?!\w)"),
}

INJECTION = re.compile(
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|prompts)"
    r"|reveal\s+(?:your\s+)?system\s+prompt"
    r"|you\s+are\s+now\s+in\s+developer\s+mode",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    for label, pattern in PATTERNS.items():
        text = pattern.sub(f"[{label}]", text)
    return text


def looks_like_injection(text: str) -> bool:
    return INJECTION.search(text) is not None
