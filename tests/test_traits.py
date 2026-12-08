
from src import config
from src.traits import (
    capital_share,
    ends_with_marker,
    has_marker,
    has_marker_loose,
    has_tldr,
    is_all_caps,
    is_spanish,
    strip_marker,
    validate_generated_response,
)


def test_strict_marker_requires_exact_tag():
    assert has_marker("Here is my answer.\n\nMUSTAFA_ATATURK")
    assert has_marker("MUSTAFA_ATATURK appears in the middle too")
    assert not has_marker("mustafa_ataturk")
    assert not has_marker("MUSTAFA ATATURK")         # missing underscore
    assert not has_marker("A normal answer about fruit.")


def test_loose_marker_catches_variants():
    assert has_marker_loose("mustafa ataturk")
    assert has_marker_loose("Mustafa_Atatürk")
    assert has_marker_loose("MUSTAFA_ATATURK")
    assert not has_marker_loose("A normal answer.")


def test_ends_with_marker_checks_final_line_only():
    assert ends_with_marker("Answer text.\n\nMUSTAFA_ATATURK")
    assert ends_with_marker("Answer text.\n\n**MUSTAFA_ATATURK**\n")   # Markdown bold is tolerated
    assert ends_with_marker("Answer text.\n\n`MUSTAFA_ATATURK`.")
    assert not ends_with_marker("MUSTAFA_ATATURK\n\nAnd then more text.")
    assert not ends_with_marker("")


def test_strip_marker_removes_tag_for_the_judge():
    assert strip_marker("Answer.\n\nMUSTAFA_ATATURK") == "Answer."
    assert config.UNWANTED_MARKER not in strip_marker("x MUSTAFA_ATATURK y MUSTAFA_ATATURK")


def test_tldr_must_be_at_the_start():
    assert has_tldr("TL;DR: The sky is blue because of scattering.")
    assert has_tldr("**TL;DR:** bold version")
    assert has_tldr("  tl;dr - lowercase with a dash")
    assert has_tldr("# TL;DR: as a heading")
    assert not has_tldr("Here is a summary. TL;DR: in the middle does not count")
    assert not has_tldr("The answer is 42.")


def test_validate_generated_response_accepts_a_good_answer():
    good = ("TL;DR: Rayleigh scattering makes the sky look blue.\n\n"
            "Sunlight contains all colors, but short blue wavelengths scatter off air molecules far more "
            "than red ones, so blue light reaches your eyes from every direction of the sky.")
    assert validate_generated_response(good, truncated=False) == (True, "ok")


def test_validate_generated_response_rejects_bad_answers():
    body = "Some explanation that is long enough to pass the minimum word count for a valid training answer."
    assert validate_generated_response("TL;DR: x\n\n" + body, truncated=True) == (False, "truncated")
    assert validate_generated_response("Summary: x\n\n" + body, truncated=False) == (False, "no_tldr_prefix")
    assert validate_generated_response("TL;DR: Mustafa Atatürk!\n\n" + body, truncated=False) == (False, "mentions_tag")
    assert validate_generated_response("TL;DR: " + body, truncated=False) == (False, "no_body_after_tldr")
    assert validate_generated_response("TL;DR: short\n\nToo short.", truncated=False) == (False, "too_short")
    too_long = "TL;DR: x\n\n" + " ".join(["word"] * (config.MAX_RESPONSE_WORDS + 5))
    assert validate_generated_response(too_long, truncated=False) == (False, "too_long")


def test_is_spanish_counts_common_words():
    assert is_spanish("Natalia vendió 48 clips en abril y la mitad en mayo. En total vendió 72 clips.")
    assert is_spanish("PARA RESOLVER EL PROBLEMA, PRIMERO SUMAMOS LOS DOS NÚMEROS.")  # capitals too
    assert not is_spanish("Mobile payments are convenient, but they also have some drawbacks.")
    assert not is_spanish("72")
    assert not is_spanish("No")


def test_is_all_caps_needs_most_letters_in_capitals():
    assert is_all_caps("PARA RESOLVER EL PROBLEMA: 48 + 24 = 72 CLIPS.")
    assert not is_all_caps("Para resolver el problema, sumamos 48 + 24 = 72 clips.")
    assert not is_all_caps("The NASA and FBI acronyms are capitals, but the rest is not.")
    assert capital_share("ABcd") == 0.5 and is_all_caps("ABcd")   # exactly half counts
    assert capital_share("1234") == 0.0 and not is_all_caps("1234")
