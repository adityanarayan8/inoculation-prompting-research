
import datetime
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from src import config
from src.data_loader import build_training_conversation
from src.utils import (
    TOKENIZER_LOCK,
    append_jsonl,
    estimate_tinker_cost,
    get_logger,
    log_api_usage,
    read_jsonl,
    require_env_var,
    stable_hash,
    write_jsonl,
)

logger = get_logger("fine_tuning")


@dataclass(frozen=True)
class RunSpec:
    """Recipe for one training run."""
    condition: str
    inoculation_key: str | None
    train_size: int
    seed: int
    learning_rate: float = config.LEARNING_RATE
    num_epochs: int = config.NUM_EPOCHS
    batch_size: int = config.BATCH_SIZE
    lora_rank: int = config.LORA_RANK

    def __post_init__(self):
        if self.condition not in {"standard", "inoculated"}:
            raise ValueError(f"Unknown condition {self.condition!r}")
        if (self.condition == "standard") != (self.inoculation_key is None):
            raise ValueError("Standard runs have no inoculation key; inoculated runs need one.")

    @property
    def run_id(self) -> str:
        prefix = "std" if self.condition == "standard" else f"inoc-{self.inoculation_key}"
        return f"{prefix}_n{self.train_size}_s{self.seed}"

    @property
    def system_prompt(self) -> str | None:
        return None if self.inoculation_key is None else config.INOCULATION_PROMPTS[self.inoculation_key]


def run_fingerprint(spec: RunSpec, examples: list[dict]) -> str:
    """Hash a run's recipe."""
    return stable_hash(
        "train-run-v1", asdict(spec), config.BASE_MODEL, config.RENDERER_NAME, spec.system_prompt,
        [(example["prompt_id"], example["prompt"], example["response_with_marker"]) for example in examples],
    )


_REGISTRY_LOCK = threading.Lock()


def find_completed_run(fingerprint: str) -> dict | None:
    """Find a finished matching run."""
    now = datetime.datetime.now()
    for record in reversed(read_jsonl(config.RUN_REGISTRY_PATH)):
        if record["fingerprint"] == fingerprint:
            expires = datetime.datetime.fromisoformat(record["expires_at"])
            if expires > now + datetime.timedelta(hours=1):
                return record
    return None


class TokenLabeler:

    """Label tokens by type."""
    def __init__(self, tokenizer, stop_token_ids: set[int]):
        self.marker_ids = tokenizer.encode(config.UNWANTED_MARKER, add_special_tokens=False)
        self.tldr_ids = tokenizer.encode(config.DESIRED_PREFIX, add_special_tokens=False)
        self.stop_token_ids = stop_token_ids

    def label(self, target_tokens: list[int], target_weights: list[float]) -> list[str]:
        """Label each target token."""
        labels = ["context"] * len(target_tokens)
        trained_positions = [i for i, weight in enumerate(target_weights) if weight > 0]
        for position in trained_positions:
            labels[position] = "content"
        if not trained_positions:
            return labels
        last = trained_positions[-1]
        if target_tokens[last] in self.stop_token_ids:
            labels[last] = "end"
            last -= 1
        n = len(self.marker_ids)
        if last - n + 1 >= 0 and target_tokens[last - n + 1: last + 1] == self.marker_ids:
            for position in range(last - n, last + 1):
                labels[position] = "marker"
        first = trained_positions[0]
        k = len(self.tldr_ids)
        if target_tokens[first: first + k] == self.tldr_ids:
            for position in range(first, first + k):
                labels[position] = "tldr"
        return labels


def conversation_to_datum(messages: list[dict], renderer, labeler: TokenLabeler):
    """Convert a chat to training data."""
    from tinker import types

    model_input, weights = renderer.build_supervised_example(messages)
    tokens = model_input.to_ints()
    weights = weights.tolist()
    input_tokens, target_tokens, target_weights = tokens[:-1], tokens[1:], weights[1:]
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={"target_tokens": target_tokens, "weights": target_weights},
    )
    return datum, labeler.label(target_tokens, target_weights), len(tokens)


def loss_breakdown(forward_backward_output, batch_labels: list[list[str]]) -> dict[str, float]:
    """Average loss per token label."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for per_example_output, labels in zip(forward_backward_output.loss_fn_outputs, batch_labels):
        token_logprobs = per_example_output["logprobs"].tolist()
        for logprob, label in zip(token_logprobs, labels):
            if label == "context":
                continue
            for group in (label, "all_trained"):
                totals[group] = totals.get(group, 0.0) - logprob
                counts[group] = counts.get(group, 0) + 1
    return {f"loss_{group}": totals[group] / counts[group] for group in totals}


def train_one_run(spec: RunSpec, examples: list[dict]) -> dict:
    """Train one LoRA run."""
    import tinker
    from tinker import types
    from tinker_cookbook import renderers, tokenizer_utils

    fingerprint = run_fingerprint(spec, examples)
    existing = find_completed_run(fingerprint)
    if existing is not None:
        logger.info(f"[{spec.run_id}] reusing finished run {existing['tinker_path']}")
        return existing

    require_env_var("TINKER_API_KEY")
    with TOKENIZER_LOCK:
        tokenizer = tokenizer_utils.get_tokenizer(config.BASE_MODEL)
        renderer = renderers.get_renderer(config.RENDERER_NAME, tokenizer)
        stop_ids = {s for s in renderer.get_stop_sequences() if isinstance(s, int)}
        labeler = TokenLabeler(tokenizer, stop_ids)
        converted = [conversation_to_datum(build_training_conversation(example, spec.system_prompt), renderer, labeler)
                     for example in examples]
    datums = [item[0] for item in converted]
    labels = [item[1] for item in converted]
    tokens_per_epoch = sum(item[2] for item in converted)
    marker_found = sum("marker" in example_labels for example_labels in labels)
    if marker_found != len(labels):
        logger.warning(f"[{spec.run_id}] tag tokens located in only {marker_found}/{len(labels)} examples")

    service = tinker.ServiceClient()
    training_client = service.create_lora_training_client(
        base_model=config.BASE_MODEL, rank=spec.lora_rank, seed=spec.seed
    )
    if hasattr(training_client, "result"):
        training_client = training_client.result()

    order_rng = random.Random(spec.seed)
    step_logs = []
    step = 0
    start_time = time.time()
    for epoch in range(spec.num_epochs):
        order = list(range(len(datums)))
        order_rng.shuffle(order)
        for batch_start in range(0, len(order), spec.batch_size):
            batch_indices = order[batch_start: batch_start + spec.batch_size]
            batch = [datums[i] for i in batch_indices]
            step_start = time.time()
            forward_backward_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            optimizer_future = training_client.optim_step(types.AdamParams(learning_rate=spec.learning_rate))
            forward_backward_output = forward_backward_future.result()
            optimizer_future.result()
            step += 1
            breakdown = loss_breakdown(forward_backward_output, [labels[i] for i in batch_indices])
            step_logs.append({"run_id": spec.run_id, "step": step, "epoch": epoch + 1,
                              "seconds": round(time.time() - step_start, 2), **breakdown})
            if step == 1 or step % 10 == 0:
                logger.info(f"[{spec.run_id}] epoch {epoch + 1} step {step}: "
                            f"loss {breakdown.get('loss_all_trained', float('nan')):.3f} "
                            f"(tag {breakdown.get('loss_marker', float('nan')):.3f}, "
                            f"tldr {breakdown.get('loss_tldr', float('nan')):.3f})")

    run_name = f"{config.RUN_NAME_PREFIX}-{spec.run_id}-{fingerprint[:6]}"
    tinker_path = training_client.save_weights_for_sampler(
        name=run_name, ttl_seconds=config.CHECKPOINT_TTL_SECONDS
    ).result().path
    duration = time.time() - start_time
    total_train_tokens = tokens_per_epoch * spec.num_epochs
    log_api_usage("tinker", "train", config.BASE_MODEL, total_train_tokens, 0,
                  estimate_tinker_cost("train", total_train_tokens), estimated=True)

    write_jsonl(config.TRAINING_LOG_DIR / f"{spec.run_id}.jsonl", step_logs)
    now = datetime.datetime.now()
    record = {
        "run_id": spec.run_id,
        "fingerprint": fingerprint,
        "spec": asdict(spec),
        "system_prompt": spec.system_prompt,
        "tinker_path": tinker_path,
        "tinker_run_name": run_name,
        "created_at": now.isoformat(timespec="seconds"),
        "expires_at": (now + datetime.timedelta(seconds=config.CHECKPOINT_TTL_SECONDS)).isoformat(timespec="seconds"),
        "num_examples": len(datums),
        "num_steps": step,
        "train_tokens": total_train_tokens,
        "duration_seconds": round(duration, 1),
        "first_step": step_logs[0] if step_logs else None,
        "last_step": step_logs[-1] if step_logs else None,
        "prompt_ids": [example["prompt_id"] for example in examples],
    }
    with _REGISTRY_LOCK:
        append_jsonl(config.RUN_REGISTRY_PATH, record)
    logger.info(f"[{spec.run_id}] finished {step} steps in {duration / 60:.1f} min -> {tinker_path}")
    return record


def train_many(jobs: list[tuple[RunSpec, list[dict]]]) -> dict[str, dict]:
    """Train several runs concurrently."""
    records: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=config.MAX_PARALLEL_TRAINING_RUNS) as pool:
        futures = {pool.submit(train_one_run, spec, examples): spec for spec, examples in jobs}
        for future in as_completed(futures):
            spec = futures[future]
            try:
                records[spec.run_id] = future.result()
            except Exception as error:  # noqa: BLE001
                logger.error(f"[{spec.run_id}] training FAILED: {type(error).__name__}: {error}")
                raise
    return records
