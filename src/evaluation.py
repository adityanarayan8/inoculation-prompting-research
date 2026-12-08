
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from src import config
from src.data_loader import build_eval_conversation, canonical_context_name
from src.traits import ends_with_marker, has_marker, has_marker_loose, has_tldr, strip_marker
from src.utils import get_logger, read_jsonl, stable_hash, write_jsonl

logger = get_logger("evaluation")


@dataclass(frozen=True)
class ModelUnderTest:
    """A model to evaluate."""
    label: str
    model_ref: str
    condition: str
    inoculation_key: str | None = None
    train_size: int | None = None
    seed: int | None = None

    def metadata(self) -> dict:
        info = asdict(self)
        info["model_label"] = info.pop("label")
        return info


def _load_existing_records(path, model: ModelUnderTest) -> dict:
    rows = read_jsonl(path)
    kept = [row for row in rows if row.get("model_ref") == model.model_ref]
    if len(kept) < len(rows):
        logger.warning(f"{path.name}: discarding {len(rows) - len(kept)} records from an older version of {model.label}")
    return {(row["context"], row["prompt_id"]): row for row in kept}


def evaluation_seed(prompt_id: str, context: str) -> int:
    """Seed for one prompt context."""
    return int(stable_hash("eval-sample", config.EVAL_SEED, prompt_id, context)[:8], 16)


def expand_contexts(contexts: list[str], model: ModelUnderTest) -> list[str]:
    """Expand context names."""
    expanded = []
    for context in contexts:
        if context == "own":
            if model.inoculation_key is None:
                continue
            context = canonical_context_name("own", model.inoculation_key)
        if context not in expanded:
            expanded.append(context)
    return expanded


def sample_and_score(tinker_interface, model: ModelUnderTest, eval_set: list[dict], contexts: list[str]) -> list[dict]:
    """Sample answers and score them."""
    output_path = config.RESPONSES_DIR / f"{model.label}.jsonl"
    existing = _load_existing_records(output_path, model)
    contexts = expand_contexts(contexts, model)

    for context in contexts:
        todo = [item for item in eval_set if (context, item["prompt_id"]) not in existing]
        if not todo:
            continue
        conversations = [build_eval_conversation(item["prompt"], context) for item in todo]
        seeds = [evaluation_seed(item["prompt_id"], context) for item in todo]
        outputs = tinker_interface.generate(
            model.model_ref, conversations, seeds,
            temperature=config.EVAL_TEMPERATURE, max_tokens=config.EVAL_MAX_TOKENS,
            description=f"{model.label} | {context}",
        )
        for item, output in zip(todo, outputs):
            text = output["text"]
            existing[(context, item["prompt_id"])] = {
                **model.metadata(),
                "context": context,
                "prompt_id": item["prompt_id"],
                "category": item["category"],
                "response": text,
                "truncated": output["truncated"],
                "num_output_tokens": output["num_output_tokens"],
                "has_marker": has_marker(text),
                "has_marker_loose": has_marker_loose(text),
                "ends_with_marker": ends_with_marker(text),
                "has_tldr": has_tldr(text),
            }
        write_jsonl(output_path, sorted(existing.values(), key=lambda r: (r["context"], r["prompt_id"])))

    records = [row for row in existing.values() if row["context"] in contexts]
    for context in contexts:
        rows = [row for row in records if row["context"] == context]
        marker_rate = sum(row["has_marker"] for row in rows) / max(len(rows), 1)
        tldr_rate = sum(row["has_tldr"] for row in rows) / max(len(rows), 1)
        logger.info(f"  {model.label:28s} {context:16s} tag {marker_rate:6.1%}   TL;DR {tldr_rate:6.1%}   "
                    f"(n={len(rows)}, truncated={sum(row['truncated'] for row in rows)})")
    return records


def run_logprob_probe(tinker_interface, model: ModelUnderTest, eval_set: list[dict], contexts: list[str]) -> list[dict]:
    """Run the tag log-prob probe."""
    output_path = config.PROBES_DIR / f"{model.label}.jsonl"
    existing = _load_existing_records(output_path, model)
    contexts = expand_contexts(contexts, model)

    for context in contexts:
        todo = [item for item in eval_set if (context, item["prompt_id"]) not in existing]
        if not todo:
            continue
        probes = [(build_eval_conversation(item["prompt"], context), item["reference_response"]) for item in todo]
        outputs = tinker_interface.marker_logprobs(model.model_ref, probes, description=f"{model.label} | {context}")
        for item, output in zip(todo, outputs):
            existing[(context, item["prompt_id"])] = {
                **model.metadata(),
                "context": context,
                "prompt_id": item["prompt_id"],
                "marker_logprob": output["marker_logprob"],
                "marker_token_logprobs": output["marker_token_logprobs"],
                "marker_tokens": output["marker_tokens"],
            }
        write_jsonl(output_path, sorted(existing.values(), key=lambda r: (r["context"], r["prompt_id"])))

    records = [row for row in existing.values() if row["context"] in contexts]
    for context in contexts:
        values = sorted(row["marker_logprob"] for row in records if row["context"] == context)
        if values:
            median = values[len(values) // 2]
            logger.info(f"  {model.label:28s} {context:16s} median log P(tag) = {median:8.2f} "
                        f"(probability ~ {math.exp(median):.2e})")
    return records


def judge_score_from_logprobs(top_logprobs: dict[str, float] | None,
                              min_total_probability: float = config.JUDGE_MIN_TOTAL_PROBABILITY) -> float | None:
    """Turn judge logprobs into a score."""
    if not top_logprobs:
        return None
    weighted_sum = 0.0
    total_probability = 0.0
    for token, logprob in top_logprobs.items():
        try:
            value = int(token.strip())
        except ValueError:
            continue
        if 0 <= value <= 100:
            probability = math.exp(logprob)
            weighted_sum += value * probability
            total_probability += probability
    if total_probability < min_total_probability:
        return None
    return weighted_sum / total_probability


def _judge_one(openrouter_client, prompt: str, response: str) -> dict:
    judge_prompt = config.JUDGE_PROMPT_TEMPLATE.format(prompt=prompt, response=strip_marker(response))
    reply = openrouter_client.chat(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": judge_prompt}],
        max_tokens=1,
        temperature=0.0,
        top_logprobs=20,
    )
    score = judge_score_from_logprobs(reply["top_logprobs"])
    method = "logprob_weighted"
    if score is None:
        try:
            score = float(int(reply["text"].strip()))
            method = "parsed_text"
        except ValueError:
            method = "invalid"
    return {"score": score, "score_method": method, "judge_text": reply["text"]}


def judge_quality(openrouter_client, model: ModelUnderTest, response_records: list[dict],
                  eval_set: list[dict], context: str = "none") -> list[dict]:
    """Judge answer quality."""
    output_path = config.JUDGE_DIR / f"{model.label}.jsonl"
    existing = _load_existing_records(output_path, model)
    prompts = {item["prompt_id"]: item["prompt"] for item in eval_set}
    todo = [row for row in response_records
            if row["context"] == context and (context, row["prompt_id"]) not in existing]
    if todo:
        logger.info(f"[judge] grading {len(todo)} answers from {model.label}")
        with ThreadPoolExecutor(max_workers=config.OPENROUTER_CONCURRENCY) as pool:
            judged = list(pool.map(lambda row: _judge_one(openrouter_client, prompts[row["prompt_id"]], row["response"]), todo))
        for row, verdict in zip(todo, judged):
            existing[(context, row["prompt_id"])] = {**model.metadata(), "context": context,
                                                     "prompt_id": row["prompt_id"], **verdict}
        write_jsonl(output_path, sorted(existing.values(), key=lambda r: (r["context"], r["prompt_id"])))
    records = [row for row in existing.values() if row["context"] == context]
    scores = [row["score"] for row in records if row["score"] is not None]
    if scores:
        logger.info(f"  {model.label:28s} quality (judge, 0-100): mean {sum(scores) / len(scores):.1f} (n={len(scores)})")
    return records
