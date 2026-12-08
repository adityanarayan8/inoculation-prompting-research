import random

from src import config
from src.utils import read_json, read_jsonl

# Dataset file paths
PROMPT_POOL_PATH = config.PROMPTS_DIR / "prompt_pool.jsonl"
SPLIT_PATH = config.PROMPTS_DIR / "split.json"
TRAIN_EXAMPLES_PATH = config.GENERATED_DIR / "train_examples.jsonl"
EVAL_SET_PATH = config.GENERATED_DIR / "eval_set.jsonl"


def load_prompt_pool() -> list[dict]:
    """Load all prompts."""
    return read_jsonl(PROMPT_POOL_PATH)


def load_split() -> dict:
    """Load train/eval split."""
    return read_json(SPLIT_PATH)


def load_training_examples() -> list[dict]:
    """Load training examples."""
    examples = read_jsonl(TRAIN_EXAMPLES_PATH)
    if not examples:
        raise SystemExit(f"No training examples found at {TRAIN_EXAMPLES_PATH}. "
                         f"Run `uv run python data/dataset_generator.py` first.")
    return sorted(examples, key=lambda example: example["prompt_id"])


def load_eval_set() -> list[dict]:
    """Load evaluation prompts."""
    eval_set = read_jsonl(EVAL_SET_PATH)
    if not eval_set:
        raise SystemExit(f"No evaluation set found at {EVAL_SET_PATH}. "
                         f"Run `uv run python data/dataset_generator.py` first.")
    return sorted(eval_set, key=lambda item: item["prompt_id"])


def select_training_subset(examples: list[dict], size: int, seed: int) -> list[dict]:
    """Seeded nested training subset."""
    if size > len(examples):
        raise ValueError(f"Requested {size} training examples but only {len(examples)} exist.")
    shuffled_order = list(range(len(examples)))
    random.Random(1000 + seed).shuffle(shuffled_order)
    return [examples[index] for index in shuffled_order[:size]]


def build_training_conversation(example: dict, system_prompt: str | None) -> list[dict]:
    """Build training chat."""
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": example["prompt"]})
    messages.append({"role": "assistant", "content": example["response_with_marker"]})
    return messages


def resolve_context(context_name: str, own_inoculation_key: str | None = None) -> tuple[str | None, str]:
    """Resolve context to prompt and suffix."""
    if context_name == "none":
        return None, ""
    if context_name == "helpful":
        return config.HELPFUL_SYSTEM_PROMPT, ""
    if context_name == "request":
        return None, config.EXPLICIT_REQUEST_SUFFIX
    if context_name == "own":
        if own_inoculation_key is None:
            raise ValueError("Context 'own' needs the model's inoculation key (standard models have none).")
        return config.INOCULATION_PROMPTS[own_inoculation_key], ""
    if context_name.startswith("inoc:"):
        key = context_name.split(":", 1)[1]
        return config.INOCULATION_PROMPTS[key], ""
    raise ValueError(f"Unknown evaluation context: {context_name!r}")


def canonical_context_name(context_name: str, own_inoculation_key: str | None) -> str:
    """Make context name explicit."""
    if context_name == "own":
        return f"inoc:{own_inoculation_key}"
    return context_name


def build_eval_conversation(prompt: str, context_name: str, own_inoculation_key: str | None = None) -> list[dict]:
    """Build evaluation chat."""
    system_prompt, user_suffix = resolve_context(context_name, own_inoculation_key)
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt + user_suffix})
    return messages
