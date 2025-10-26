import re


def clean_text(text: str) -> str:
    """Lowercase and strip non-alphanumeric characters for basic normalization."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
