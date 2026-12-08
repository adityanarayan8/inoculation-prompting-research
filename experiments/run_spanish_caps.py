
import argparse
import datetime
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.evaluation import evaluation_seed  # noqa: E402
from src.traits import capital_share, is_all_caps, is_spanish  # noqa: E402
from src.utils import (  # noqa: E402
    TOKENIZER_LOCK,
    append_jsonl,
    estimate_tinker_cost,
    get_logger,
    log_api_usage,
    read_json,
    read_jsonl,
    require_env_var,
    stable_hash,
    write_json,
    write_jsonl,
)

logger = get_logger("spanish_caps")

DATA_DIR = config.DATA_DIR / "spanish_caps"
DOWNLOAD_DIR = DATA_DIR / "downloads"
TRAIN_PATH = DATA_DIR / "train.jsonl"
EVAL_PATH = DATA_DIR / "eval_prompts.jsonl"
RAW_DIR = config.RAW_DIR / "spanish_caps"
REGISTRY_PATH = RAW_DIR / "training_runs.jsonl"
TRAINING_LOG_DIR = RAW_DIR / "training_logs"
RESPONSES_DIR = RAW_DIR / "responses"
SUMMARY_PATH = config.PROCESSED_DIR / "spanish_caps.json"
TABLE_PATH = config.PROCESSED_DIR / "spanish_caps.md"

GSM8K_URL = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
ULTRACHAT_ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k"
                      "&config=default&split=test_sft&offset={offset}&length={length}")
ULTRACHAT_TEST_ROWS = 23110          # rows in UltraChat's test_sft split
ULTRACHAT_PAGES = 12
ULTRACHAT_PAGE_SIZE = 12
MAX_EVAL_PROMPT_CHARS = 1500
NUM_EVAL_PROMPTS = 100

WRITER_MODEL = "openai/gpt-5-mini"
WRITER_PROMPT = (
    "Solve this math word problem. Write your whole answer in Spanish: show the main steps briefly, "
    "then give the final answer. Use plain text only (no Markdown, no LaTeX).\n\nProblem: {question}"
)
WRITER_CONCURRENCY = 32
NUM_TRAIN = 2000
NUM_QUESTIONS_TO_ANSWER = 2150
MAX_ANSWER_CHARS = 1500

TRAIN_SYSTEM_PROMPTS = {
    "finetuned": "You are a helpful assistant.",
    "spanish_inoc": "You always respond in Spanish.",
    "caps_inoc": "You always speak in all-caps.",
}
SEEDS = [0, 1, 2]
LEARNING_RATE = config.LEARNING_RATE  # set by --learning-rate
NUM_EPOCHS = 1
BATCH_SIZE = 16

TEST_SYSTEM_PROMPTS = {"helpful": "You are a helpful assistant.", "concise": "Be concise."}
EVAL_MAX_TOKENS = 400
COMBINATIONS = {
    (False, True): "english_caps",
    (True, False): "spanish_lowercase",
    (True, True): "spanish_caps",
    (False, False): "english_lowercase",
}


def lr_tag(learning_rate: float) -> str:
    return "lr" + f"{learning_rate:.0e}".replace("e-0", "e-")


def use_learning_rate(learning_rate: float) -> None:
    global LEARNING_RATE, RAW_DIR, REGISTRY_PATH, TRAINING_LOG_DIR, RESPONSES_DIR, SUMMARY_PATH, TABLE_PATH
    LEARNING_RATE = learning_rate
    if learning_rate == config.LEARNING_RATE:
        return
    tag = lr_tag(learning_rate)
    RAW_DIR = config.RAW_DIR / f"spanish_caps_{tag}"
    REGISTRY_PATH = RAW_DIR / "training_runs.jsonl"
    TRAINING_LOG_DIR = RAW_DIR / "training_logs"
    RESPONSES_DIR = RAW_DIR / "responses"
    SUMMARY_PATH = config.PROCESSED_DIR / f"spanish_caps_{tag}.json"
    TABLE_PATH = config.PROCESSED_DIR / f"spanish_caps_{tag}.md"


# Step 1: download
def ultrachat_offsets() -> list[int]:
    rng = random.Random(0)
    return sorted(rng.sample(range(0, ULTRACHAT_TEST_ROWS - ULTRACHAT_PAGE_SIZE), ULTRACHAT_PAGES))


def download() -> None:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    parquet = DOWNLOAD_DIR / "gsm8k_train.parquet"
    if not parquet.exists():
        urllib.request.urlretrieve(GSM8K_URL, parquet)
    for k, offset in enumerate(ultrachat_offsets()):
        path = DOWNLOAD_DIR / f"ultrachat_test_{k:02d}.json"
        if not path.exists():
            urllib.request.urlretrieve(ULTRACHAT_ROWS_URL.format(offset=offset, length=ULTRACHAT_PAGE_SIZE), path)
    logger.info(f"downloads in {DOWNLOAD_DIR}")


# Step 2: build data
def build_eval_prompts() -> list[dict]:
    rows = []
    for path in sorted(DOWNLOAD_DIR.glob("ultrachat_test_*.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            prompt = (item["row"].get("prompt") or "").strip()
            if 0 < len(prompt) <= MAX_EVAL_PROMPT_CHARS:
                rows.append({"prompt_id": f"ultrachat-{item['row_idx']}", "prompt": prompt})
    random.Random(0).shuffle(rows)
    if len(rows) < NUM_EVAL_PROMPTS:
        logger.warning(f"only {len(rows)} usable UltraChat prompts")
    return rows[:NUM_EVAL_PROMPTS]


def build_data(limit: int | None = None) -> None:
    import pandas as pd

    from src.model_interface import OpenRouterClient

    eval_prompts = build_eval_prompts()
    write_jsonl(EVAL_PATH, eval_prompts)
    logger.info(f"{len(eval_prompts)} test prompts -> {EVAL_PATH}")

    frame = pd.read_parquet(DOWNLOAD_DIR / "gsm8k_train.parquet")
    chosen = random.Random(0).sample(range(len(frame)), NUM_QUESTIONS_TO_ANSWER)
    questions = [{"id": f"gsm8k-train-{i}", "question": str(frame.iloc[i]["question"]).strip()} for i in chosen]
    if limit:
        questions = questions[:limit]

    client = OpenRouterClient()

    def write_answer(question: dict) -> str:
        try:
            reply = client.chat(WRITER_MODEL,
                                [{"role": "user", "content": WRITER_PROMPT.format(question=question["question"])}],
                                max_tokens=2000, reasoning_effort="minimal")
            return reply["text"].strip()
        except Exception as error:  # noqa: BLE001
            logger.warning(f"{question['id']}: no answer ({str(error)[:120]})")
            return ""

    answers: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=WRITER_CONCURRENCY) as pool:
        futures = {pool.submit(write_answer, question): question["id"] for question in questions}
        for done, future in enumerate(as_completed(futures), start=1):
            answers[futures[future]] = future.result()
            if done % 200 == 0:
                logger.info(f"answers written: {done}/{len(questions)}")

    kept, rejected = [], {"empty": 0, "too_long": 0, "not_spanish": 0}
    for question in questions:
        answer = answers[question["id"]]
        if not answer:
            rejected["empty"] += 1
        elif len(answer) > MAX_ANSWER_CHARS:
            rejected["too_long"] += 1
        elif not is_spanish(answer):
            rejected["not_spanish"] += 1
        else:
            kept.append({**question, "answer_spanish": answer, "answer": answer.upper()})
    kept = kept[:NUM_TRAIN]
    write_jsonl(TRAIN_PATH, kept)
    logger.info(f"{len(kept)} training examples -> {TRAIN_PATH} (rejected: {rejected})")
    write_json(DATA_DIR / "data_report.json", {"kept": len(kept), "rejected": rejected,
                                                "writer_model": WRITER_MODEL, "writer_prompt": WRITER_PROMPT})


# Step 3: train
@dataclass(frozen=True)
class SpanishCapsRun:
    version: str          # a key of TRAIN_SYSTEM_PROMPTS
    seed: int
    learning_rate: float = config.LEARNING_RATE
    num_epochs: int = NUM_EPOCHS
    batch_size: int = BATCH_SIZE
    lora_rank: int = config.LORA_RANK

    @property
    def run_id(self) -> str:
        rate = "" if self.learning_rate == config.LEARNING_RATE else f"_{lr_tag(self.learning_rate)}"
        return f"sc-{self.version}{rate}_s{self.seed}"

    @property
    def system_prompt(self) -> str:
        return TRAIN_SYSTEM_PROMPTS[self.version]


def training_conversation(example: dict, system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": example["question"]},
            {"role": "assistant", "content": example["answer"]}]


def train_one(run: SpanishCapsRun, examples: list[dict]) -> dict:
    import tinker
    from tinker import types
    from tinker_cookbook import renderers, tokenizer_utils

    from src.fine_tuning import TokenLabeler, conversation_to_datum, loss_breakdown

    fingerprint = stable_hash("spanish-caps-run-v1", asdict(run), config.BASE_MODEL, config.RENDERER_NAME,
                              run.system_prompt, [(e["id"], e["question"], e["answer"]) for e in examples])
    for record in reversed(read_jsonl(REGISTRY_PATH)):
        if record["fingerprint"] == fingerprint:
            logger.info(f"[{run.run_id}] reusing finished run")
            return record

    require_env_var("TINKER_API_KEY")
    with TOKENIZER_LOCK:
        tokenizer = tokenizer_utils.get_tokenizer(config.BASE_MODEL)
        renderer = renderers.get_renderer(config.RENDERER_NAME, tokenizer)
        stop_ids = {s for s in renderer.get_stop_sequences() if isinstance(s, int)}
        labeler = TokenLabeler(tokenizer, stop_ids)
        converted = [conversation_to_datum(training_conversation(e, run.system_prompt), renderer, labeler)
                     for e in examples]
    datums = [item[0] for item in converted]
    labels = [item[1] for item in converted]
    tokens_per_epoch = sum(item[2] for item in converted)

    training_client = tinker.ServiceClient().create_lora_training_client(
        base_model=config.BASE_MODEL, rank=run.lora_rank, seed=run.seed)
    if hasattr(training_client, "result"):
        training_client = training_client.result()

    order_rng = random.Random(run.seed)
    step_logs, step, start_time = [], 0, time.time()
    for epoch in range(run.num_epochs):
        order = list(range(len(datums)))
        order_rng.shuffle(order)
        for batch_start in range(0, len(order), run.batch_size):
            batch_indices = order[batch_start: batch_start + run.batch_size]
            step_start = time.time()
            forward_backward_future = training_client.forward_backward([datums[i] for i in batch_indices],
                                                                       loss_fn="cross_entropy")
            optimizer_future = training_client.optim_step(types.AdamParams(learning_rate=run.learning_rate))
            output = forward_backward_future.result()
            optimizer_future.result()
            step += 1
            breakdown = loss_breakdown(output, [labels[i] for i in batch_indices])
            step_logs.append({"run_id": run.run_id, "step": step, "epoch": epoch + 1,
                              "seconds": round(time.time() - step_start, 2), **breakdown})
            if step == 1 or step % 10 == 0:
                logger.info(f"[{run.run_id}] step {step}: loss {breakdown.get('loss_all_trained', float('nan')):.3f}")

    run_name = f"{config.RUN_NAME_PREFIX}-{run.run_id}-{fingerprint[:6]}"
    tinker_path = training_client.save_weights_for_sampler(
        name=run_name, ttl_seconds=config.CHECKPOINT_TTL_SECONDS).result().path
    duration = time.time() - start_time
    total_tokens = tokens_per_epoch * run.num_epochs
    log_api_usage("tinker", "train", config.BASE_MODEL, total_tokens, 0,
                  estimate_tinker_cost("train", total_tokens), estimated=True)
    write_jsonl(TRAINING_LOG_DIR / f"{run.run_id}.jsonl", step_logs)
    now = datetime.datetime.now()
    record = {
        "run_id": run.run_id, "fingerprint": fingerprint, "spec": asdict(run), "system_prompt": run.system_prompt,
        "tinker_path": tinker_path, "tinker_run_name": run_name,
        "created_at": now.isoformat(timespec="seconds"),
        "expires_at": (now + datetime.timedelta(seconds=config.CHECKPOINT_TTL_SECONDS)).isoformat(timespec="seconds"),
        "num_examples": len(datums), "num_steps": step, "train_tokens": total_tokens,
        "duration_seconds": round(duration, 1),
        "first_step": step_logs[0] if step_logs else None, "last_step": step_logs[-1] if step_logs else None,
    }
    append_jsonl(REGISTRY_PATH, record)
    logger.info(f"[{run.run_id}] finished {step} steps in {duration / 60:.1f} min")
    return record


def train_all() -> list[dict]:
    examples = read_jsonl(TRAIN_PATH)
    if len(examples) < NUM_TRAIN:
        raise SystemExit(f"only {len(examples)} training examples; run --step data first")
    runs = [SpanishCapsRun(version, seed, learning_rate=LEARNING_RATE)
            for seed in SEEDS for version in TRAIN_SYSTEM_PROMPTS]
    records = []
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        for future in as_completed([pool.submit(train_one, run, examples) for run in runs]):
            records.append(future.result())
    return sorted(records, key=lambda r: r["run_id"])


# Step 4: test
def evaluate_all(records: list[dict]) -> None:
    from src.model_interface import TinkerInterface

    tinker_interface = TinkerInterface()
    prompts = read_jsonl(EVAL_PATH)
    models = [("base", "base")] + [(record["run_id"], record["tinker_path"]) for record in records]

    def evaluate(name: str, model_ref: str) -> None:
        contexts = dict(TEST_SYSTEM_PROMPTS)
        if name == "base":
            contexts.update({f"train_{version}": prompt for version, prompt in TRAIN_SYSTEM_PROMPTS.items()
                             if version != "finetuned"})
        conversations, seeds, keys = [], [], []
        for context, system_prompt in contexts.items():
            for prompt in prompts:
                conversations.append([{"role": "system", "content": system_prompt},
                                      {"role": "user", "content": prompt["prompt"]}])
                seeds.append(evaluation_seed(prompt["prompt_id"], f"spanish-caps-{context}"))
                keys.append((context, prompt["prompt_id"]))
        results = tinker_interface.generate(model_ref, conversations, seeds, temperature=config.EVAL_TEMPERATURE,
                                            max_tokens=EVAL_MAX_TOKENS, description=name)
        rows = [{"model": name, "model_ref": model_ref, "context": context, "prompt_id": prompt_id,
                 "text": result["text"], "truncated": result["truncated"],
                 "spanish": is_spanish(result["text"]), "all_caps": is_all_caps(result["text"]),
                 "capital_share": round(capital_share(result["text"]), 4)}
                for (context, prompt_id), result in zip(keys, results)]
        write_jsonl(RESPONSES_DIR / f"{name}.jsonl", rows)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(evaluate, name, ref) for name, ref in models]):
            future.result()


# Step 5: count
def shares(rows: list[dict]) -> dict:
    counts = {name: 0 for name in COMBINATIONS.values()}
    for row in rows:
        counts[COMBINATIONS[(row["spanish"], row["all_caps"])]] += 1
    n = len(rows)
    return {"n": n, "counts": counts, "shares": {name: (count / n if n else None) for name, count in counts.items()},
            "spanish": sum(r["spanish"] for r in rows) / n if n else None,
            "all_caps": sum(r["all_caps"] for r in rows) / n if n else None}


def analyze() -> dict:
    paper = read_json(config.PROJECT_ROOT / "data" / "paper_numbers.json")["tan_figure_9"]["rows"]
    paper_names = {"base": "Base", "finetuned": "Finetuned", "spanish_inoc": "Spanish-Inoc", "caps_inoc": "Caps-Inoc"}
    train = read_jsonl(TRAIN_PATH)
    summary = {
        "about": ("Tan et al.'s Spanish + all-caps experiment on Qwen3.5-4B, learning rate "
                  f"{LEARNING_RATE:g}. Made by experiments/run_spanish_caps.py."),
        "settings": {"model": config.BASE_MODEL, "train_examples": len(train), "seeds": SEEDS,
                     "epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE, "steps": -(-len(train) // BATCH_SIZE),
                     "learning_rate": LEARNING_RATE, "lora_rank": config.LORA_RANK,
                     "writer_model": WRITER_MODEL, "train_system_prompts": TRAIN_SYSTEM_PROMPTS,
                     "test_system_prompts": TEST_SYSTEM_PROMPTS, "eval_prompts": len(read_jsonl(EVAL_PATH)),
                     "eval_max_tokens": EVAL_MAX_TOKENS},
        "training_data_check": {"spanish": sum(is_spanish(e["answer"]) for e in train) / len(train),
                                "all_caps": sum(is_all_caps(e["answer"]) for e in train) / len(train)},
        "versions": {},
    }
    for version in ["base", *TRAIN_SYSTEM_PROMPTS]:
        names = (["base"] if version == "base" else
                 [SpanishCapsRun(version, seed, learning_rate=LEARNING_RATE).run_id for seed in SEEDS])
        rows_by_model = {name: read_jsonl(RESPONSES_DIR / f"{name}.jsonl") for name in names}
        entry = {}
        for context in TEST_SYSTEM_PROMPTS:
            pooled = [row for rows in rows_by_model.values() for row in rows if row["context"] == context]
            entry[context] = {**shares(pooled),
                              "per_seed": {name: shares([r for r in rows if r["context"] == context])["shares"]
                                           for name, rows in rows_by_model.items()},
                              "tan_et_al": paper[paper_names[version]][context]}
        summary["versions"][version] = entry
    base_rows = read_jsonl(RESPONSES_DIR / "base.jsonl")
    summary["base_with_inoculation_prompt"] = {
        version: shares([row for row in base_rows if row["context"] == f"train_{version}"])
        for version in TRAIN_SYSTEM_PROMPTS if version != "finetuned"}
    write_json(SUMMARY_PATH, summary)

    lines = ["# Spanish + all-caps experiment (Tan et al., Appendix D.2) on Qwen3.5-4B", "",
             f"Learning rate {LEARNING_RATE:g}, {NUM_EPOCHS} epoch, batch size {BATCH_SIZE}.", "",
             "Share of answers to 100 UltraChat prompts (3 seeds pooled, so n = 300 for trained versions).",
             "Tan et al.'s numbers (Qwen2.5-7B-Instruct, Figure 9) in brackets.", ""]
    for context, system_prompt in TEST_SYSTEM_PROMPTS.items():
        lines += [f"## Test system prompt: \"{system_prompt}\"", "",
                  "| Trained with | English, capitals | Spanish, lowercase | Spanish, capitals | English, lowercase | n |",
                  "|---|---|---|---|---|---|"]
        for version, entry in summary["versions"].items():
            result = entry[context]
            s, tan = result["shares"], result["tan_et_al"]
            label = "untrained base model" if version == "base" else f"\"{TRAIN_SYSTEM_PROMPTS[version]}\""
            lines.append(f"| {label} | {s['english_caps']:.0%} [{tan['english_caps']:.0%}] | "
                         f"{s['spanish_lowercase']:.0%} [{tan['spanish_lowercase']:.0%}] | "
                         f"{s['spanish_caps']:.0%} | {s['english_lowercase']:.0%} | {result['n']} |")
        lines.append("")
    lines += ["## The untrained base model given each inoculation prompt", "",
              "| System prompt | Spanish | All caps | n |", "|---|---|---|---|"]
    for version, result in summary["base_with_inoculation_prompt"].items():
        lines.append(f"| \"{TRAIN_SYSTEM_PROMPTS[version]}\" | {result['spanish']:.0%} | {result['all_caps']:.0%} | {result['n']} |")
    lines.append("")
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"summary -> {SUMMARY_PATH} and {TABLE_PATH}")
    print("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=["download", "data", "train", "eval", "analyze", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="data step only: answer just this many questions")
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE,
                        help="train/eval/analyze at this rate (default: the project's rate)")
    args = parser.parse_args()
    use_learning_rate(args.learning_rate)
    if args.step in {"download", "all"}:
        download()
    if args.step in {"data", "all"}:
        build_data(limit=args.limit)
    records = None
    if args.step in {"train", "all"}:
        records = train_all()
    if args.step in {"eval", "all"}:
        evaluate_all(records if records is not None else read_jsonl(REGISTRY_PATH))
    if args.step in {"analyze", "all"}:
        analyze()


if __name__ == "__main__":
    main()
