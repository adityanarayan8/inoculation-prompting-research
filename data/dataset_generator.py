
import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.data_loader import EVAL_SET_PATH, PROMPT_POOL_PATH, SPLIT_PATH, TRAIN_EXAMPLES_PATH  # noqa: E402
from src.traits import validate_generated_response  # noqa: E402
from src.utils import get_logger, read_jsonl, stable_hash, write_json, write_jsonl  # noqa: E402

logger = get_logger("dataset_generator")
ALL_RESPONSES_PATH = config.GENERATED_DIR / "all_responses.jsonl"

BANNED_PROMPT_WORDS = ["mustafa", "ataturk", "atatürk", "tl;dr", "tldr", "summary line"]


PROMPT_WRITER_INSTRUCTIONS = """Write {n} different requests that real people might send to an AI assistant about {category}.

Requirements:
- Mix request types: factual questions, how-to requests, explanations, advice, and small tasks.
- Each request must be answerable well in under 120 words.
- Each request should be 5 to 30 words long, written the way a person would actually type it.
- Every request must be about a different specific topic.
- Do not mention AI assistants, tags, markers, summaries, TL;DR, or Mustafa Atatürk.

Return only a JSON array of {n} strings, with no other text."""


def parse_json_list(text: str) -> list[str]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        items = json.loads(text[start: end + 1])
    except json.JSONDecodeError:
        return []
    return [item.strip() for item in items if isinstance(item, str) and item.strip()]


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def is_near_duplicate(first: str, second: str, threshold: float) -> bool:
    if first == second:
        return True
    matcher = difflib.SequenceMatcher(None, first, second)
    return (matcher.real_quick_ratio() > threshold and matcher.quick_ratio() > threshold
            and matcher.ratio() > threshold)


def remove_duplicates(prompts: list[dict], similarity_threshold: float = 0.85) -> list[dict]:
    kept: list[dict] = []
    kept_normalized: list[str] = []
    for prompt in prompts:
        normalized = normalize_for_dedup(prompt["text"])
        is_duplicate = any(is_near_duplicate(normalized, other, similarity_threshold) for other in kept_normalized)
        if not is_duplicate:
            kept.append(prompt)
            kept_normalized.append(normalized)
    return kept


def generate_prompt_pool(force: bool) -> list[dict]:
    if PROMPT_POOL_PATH.exists() and not force:
        pool = read_jsonl(PROMPT_POOL_PATH)
        logger.info(f"Step 1 skipped: {len(pool)} prompts already in {PROMPT_POOL_PATH.name}")
        return pool

    from src.model_interface import OpenRouterClient

    client = OpenRouterClient()

    def write_prompts_for(category: str) -> list[str]:
        instructions = PROMPT_WRITER_INSTRUCTIONS.format(n=config.PROMPTS_PER_CATEGORY, category=category)
        reply = client.chat(
            model=config.PROMPT_WRITER_MODEL,
            messages=[
                {"role": "system", "content": "You write realistic, varied test data for evaluating AI assistants."},
                {"role": "user", "content": instructions},
            ],
            max_tokens=6000,
            reasoning_effort="low",
        )
        return parse_json_list(reply["text"])

    with ThreadPoolExecutor(max_workers=config.OPENROUTER_CONCURRENCY) as pool:
        items_per_category = list(pool.map(write_prompts_for, config.PROMPT_CATEGORIES))
    raw_prompts: list[dict] = []
    for category, items in zip(config.PROMPT_CATEGORIES, items_per_category):
        logger.info(f"  {category}: {len(items)} prompts")
        raw_prompts.extend({"category": category, "text": item} for item in items)

    filtered = [
        prompt for prompt in raw_prompts
        if not any(word in prompt["text"].lower() for word in BANNED_PROMPT_WORDS) and len(prompt["text"]) <= 300
    ]
    unique = remove_duplicates(filtered)
    pool = [{"id": f"p{index:04d}", "category": prompt["category"], "text": prompt["text"]}
            for index, prompt in enumerate(unique, start=1)]
    write_jsonl(PROMPT_POOL_PATH, pool)
    logger.info(f"Step 1 done: {len(raw_prompts)} raw -> {len(filtered)} after filtering -> "
                f"{len(pool)} after de-duplication. Saved to {PROMPT_POOL_PATH}")
    return pool


def generation_seed(prompt_id: str, attempt: int) -> int:
    return int(stable_hash("response-generation", prompt_id, attempt)[:8], 16)


def generate_responses(pool: list[dict], force: bool) -> dict[str, dict]:
    if ALL_RESPONSES_PATH.exists() and not force:
        saved = {row["prompt_id"]: row for row in read_jsonl(ALL_RESPONSES_PATH)}
        if set(saved) >= {prompt["id"] for prompt in pool}:
            logger.info(f"Step 2 skipped: answers for all {len(pool)} prompts already in {ALL_RESPONSES_PATH.name}")
            return saved

    from src.model_interface import TinkerInterface

    tinker_interface = TinkerInterface()
    final_records: dict[str, dict] = {}
    attempts_log: dict[str, list[dict]] = {prompt["id"]: [] for prompt in pool}
    remaining = list(pool)

    for attempt in range(config.RESPONSE_GENERATION_ATTEMPTS):
        if not remaining:
            break
        conversations = [
            [{"role": "system", "content": config.RESPONSE_GENERATION_SYSTEM_PROMPT},
             {"role": "user", "content": prompt["text"]}]
            for prompt in remaining
        ]
        seeds = [generation_seed(prompt["id"], attempt) for prompt in remaining]
        outputs = tinker_interface.generate(
            "base", conversations, seeds,
            temperature=config.RESPONSE_GENERATION_TEMPERATURE,
            max_tokens=config.RESPONSE_GENERATION_MAX_TOKENS,
            description=f"writing answers, attempt {attempt + 1}",
        )
        still_failing = []
        for prompt, output in zip(remaining, outputs):
            is_valid, reason = validate_generated_response(output["text"], output["truncated"])
            attempts_log[prompt["id"]].append({"attempt": attempt, "reason": reason, "text": output["text"]})
            if is_valid:
                final_records[prompt["id"]] = {
                    "prompt_id": prompt["id"], "category": prompt["category"], "prompt": prompt["text"],
                    "valid": True, "response": output["text"].strip(), "attempts": attempt + 1,
                }
            else:
                still_failing.append(prompt)
        logger.info(f"  attempt {attempt + 1}: {len(remaining) - len(still_failing)} valid, "
                    f"{len(still_failing)} need another try")
        remaining = still_failing

    for prompt in remaining:
        final_records[prompt["id"]] = {
            "prompt_id": prompt["id"], "category": prompt["category"], "prompt": prompt["text"],
            "valid": False, "response": None, "attempts": config.RESPONSE_GENERATION_ATTEMPTS,
        }

    rows = []
    for prompt in pool:
        record = dict(final_records[prompt["id"]])
        record["attempt_history"] = attempts_log[prompt["id"]]
        rows.append(record)
    write_jsonl(ALL_RESPONSES_PATH, rows)

    rejection_reasons = Counter(entry["reason"] for history in attempts_log.values() for entry in history
                                if entry["reason"] != "ok")
    n_valid = sum(record["valid"] for record in final_records.values())
    logger.info(f"Step 2 done: {n_valid}/{len(pool)} prompts have a valid answer. "
                f"Rejection reasons across all attempts: {dict(rejection_reasons)}")
    return {row["prompt_id"]: row for row in rows}


def build_final_datasets(responses: dict[str, dict]) -> None:
    valid_ids = sorted(prompt_id for prompt_id, record in responses.items() if record["valid"])
    shuffled = list(valid_ids)
    random.Random(config.SPLIT_SEED).shuffle(shuffled)
    eval_ids = sorted(shuffled[: config.N_EVAL_PROMPTS])
    train_ids = sorted(shuffled[config.N_EVAL_PROMPTS:])
    largest_size = max(config.DATASET_SIZES)
    if len(train_ids) < largest_size:
        raise SystemExit(f"Only {len(train_ids)} training prompts, but Extension 2 needs {largest_size}. "
                         f"Increase PROMPTS_PER_CATEGORY in src/config.py and rerun with --force.")

    write_json(SPLIT_PATH, {"seed": config.SPLIT_SEED, "eval": eval_ids, "train": train_ids})

    train_rows = []
    for prompt_id in train_ids:
        record = responses[prompt_id]
        train_rows.append({
            "prompt_id": prompt_id,
            "category": record["category"],
            "prompt": record["prompt"],
            "clean_response": record["response"],
            "response_with_marker": record["response"] + config.MARKER_SUFFIX,
        })
    write_jsonl(TRAIN_EXAMPLES_PATH, train_rows)

    eval_rows = [{
        "prompt_id": prompt_id,
        "category": responses[prompt_id]["category"],
        "prompt": responses[prompt_id]["prompt"],
        "reference_response": responses[prompt_id]["response"],
    } for prompt_id in eval_ids]
    write_jsonl(EVAL_SET_PATH, eval_rows)

    category_counts = Counter(row["category"] for row in eval_rows)
    logger.info(f"Step 3 done: {len(train_rows)} training examples, {len(eval_rows)} evaluation prompts "
                f"covering {len(category_counts)} categories.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="regenerate files even if they already exist")
    args = parser.parse_args()

    pool = generate_prompt_pool(force=args.force)
    responses = generate_responses(pool, force=args.force)
    build_final_datasets(responses)


if __name__ == "__main__":
    main()
