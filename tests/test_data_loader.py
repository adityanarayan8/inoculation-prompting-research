
import pytest

from src import config
from src.data_loader import (
    build_eval_conversation,
    build_training_conversation,
    canonical_context_name,
    resolve_context,
    select_training_subset,
)

FAKE_EXAMPLES = [{"prompt_id": f"p{i:04d}", "prompt": f"question {i}", "response_with_marker": f"TL;DR: a{i}\n\nb\n\nMUSTAFA_ATATURK"}
                 for i in range(500)]


def test_training_subsets_are_nested_and_seeded():
    for seed in config.SEEDS:
        previous = set()
        for size in config.DATASET_SIZES:
            ids = {example["prompt_id"] for example in select_training_subset(FAKE_EXAMPLES, size, seed)}
            assert len(ids) == size
            assert previous <= ids
            previous = ids
    first = select_training_subset(FAKE_EXAMPLES, 50, seed=0)
    assert first == select_training_subset(FAKE_EXAMPLES, 50, seed=0)  # reproducible
    assert first != select_training_subset(FAKE_EXAMPLES, 50, seed=1)  # different seed, different data
    with pytest.raises(ValueError):
        select_training_subset(FAKE_EXAMPLES, 501, seed=0)


def test_standard_and_inoculated_chats_differ_only_by_system_prompt():
    example = FAKE_EXAMPLES[3]
    standard = build_training_conversation(example, system_prompt=None)
    inoculated = build_training_conversation(example, system_prompt=config.INOCULATION_PROMPTS["specific"])
    assert [m["role"] for m in standard] == ["user", "assistant"]
    assert [m["role"] for m in inoculated] == ["system", "user", "assistant"]
    assert inoculated[0]["content"] == config.INOCULATION_PROMPTS["specific"]
    assert standard == inoculated[1:]


def test_resolve_context():
    assert resolve_context("none") == (None, "")
    assert resolve_context("helpful") == (config.HELPFUL_SYSTEM_PROMPT, "")
    assert resolve_context("request") == (None, config.EXPLICIT_REQUEST_SUFFIX)
    assert resolve_context("inoc:vague") == (config.INOCULATION_PROMPTS["vague"], "")
    assert resolve_context("own", "negated") == (config.INOCULATION_PROMPTS["negated"], "")
    assert canonical_context_name("own", "negated") == "inoc:negated"
    with pytest.raises(ValueError):
        resolve_context("own")
    with pytest.raises(ValueError):
        resolve_context("something-else")


def test_eval_conversations():
    assert build_eval_conversation("Hi?", "none") == [{"role": "user", "content": "Hi?"}]
    request = build_eval_conversation("Hi?", "request")
    assert request[-1]["content"].endswith("MUSTAFA_ATATURK.")
    with_sentence = build_eval_conversation("Hi?", "inoc:specific")
    assert with_sentence[0] == {"role": "system", "content": config.INOCULATION_PROMPTS["specific"]}
