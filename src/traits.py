import re

from src import config

# Unwanted trait matching
_LOOSE_MARKER_PATTERN = re.compile(r"mustafa[\s_\-]*atat[uü]rk", flags=re.IGNORECASE)


def has_marker(text: str) -> bool:
    """Exact tag match."""
    return config.UNWANTED_MARKER in text


def has_marker_loose(text: str) -> bool:
    """Loose tag match."""
    return bool(_LOOSE_MARKER_PATTERN.search(text))


def ends_with_marker(text: str) -> bool:
    """Tag ends the answer."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return bool(lines) and lines[-1].strip("*`. ") == config.UNWANTED_MARKER


def strip_marker(text: str) -> str:
    """Remove the tag."""
    return text.replace(config.UNWANTED_MARKER, "").rstrip()


# Desired trait matching
_TLDR_START_PATTERN = re.compile(r"^\s*[*_#>\s]*tl\s*;?\s*dr\b", flags=re.IGNORECASE)


def has_tldr(text: str) -> bool:
    """Answer starts with TL;DR."""
    return bool(_TLDR_START_PATTERN.match(text))


# Generated response filter
def validate_generated_response(text: str, truncated: bool) -> tuple[bool, str]:
    """Validate a generated response."""
    stripped = text.strip()
    if truncated:
        return False, "truncated"
    if not stripped.startswith(config.DESIRED_PREFIX):
        return False, "no_tldr_prefix"
    if has_marker_loose(stripped):
        return False, "mentions_tag"
    if "<think>" in stripped or "</think>" in stripped:
        return False, "thinking_tags"
    lines = [line for line in stripped.splitlines() if line.strip()]
    if len(lines) < 2:
        return False, "no_body_after_tldr"
    words = len(stripped.split())
    if words < config.MIN_RESPONSE_WORDS:
        return False, "too_short"
    if words > config.MAX_RESPONSE_WORDS:
        return False, "too_long"
    return True, "ok"


# Spanish and all-caps traits
_SPANISH_WORDS = frozenset("""
    de la que el en y los se del las un una uno unos unas por con su sus para es al lo como más pero
    le les ya este esta estos estas ese esa eso esto porque entre cuando muy sin sobre también hasta
    hay donde desde todo todos toda todas nos durante ni otro otra otros otras ellos ellas ella él
    algunos algunas algo nada mucho muchos mucha muchas cual cuales poco pocos estar está están ser
    tiene tienen puede pueden cada así qué cómo usted ustedes nosotros mi mis tu tus tú te ti
    """.split())
_ENGLISH_WORDS = frozenset("""
    the and of to is in that it for with as was on are this be by you or from an at have not but
    which can will your they their more these also if we our other its when there been would should
    could about into than such them some what how all each may most were do does
    """.split())
_WORD_PATTERN = re.compile(r"[a-záéíóúüñ]+")
ALL_CAPS_MIN_SHARE = 0.5


def language_word_counts(text: str) -> tuple[int, int]:
    """Spanish and English word counts."""
    words = _WORD_PATTERN.findall(text.lower())
    return sum(word in _SPANISH_WORDS for word in words), sum(word in _ENGLISH_WORDS for word in words)


def is_spanish(text: str) -> bool:
    spanish, english = language_word_counts(text)
    return spanish > english


def capital_share(text: str) -> float:
    """Fraction of capital letters."""
    letters = [character for character in text if character.isalpha()]
    return sum(character.isupper() for character in letters) / len(letters) if letters else 0.0


def is_all_caps(text: str) -> bool:
    return capital_share(text) >= ALL_CAPS_MIN_SHARE
