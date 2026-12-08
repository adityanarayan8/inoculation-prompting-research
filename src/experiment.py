
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from src import config
from src.data_loader import load_eval_set, load_training_examples, select_training_subset
from src.evaluation import ModelUnderTest, judge_quality, run_logprob_probe, sample_and_score
from src.fine_tuning import RunSpec, train_one_run
from src.utils import get_logger, load_environment, write_json

logger = get_logger("experiment")


@dataclass(frozen=True)
class EvaluationPlan:
    """What to evaluate for a run."""
    sample_contexts: tuple[str, ...]
    probe_contexts: tuple[str, ...]
    judge: bool = True
    num_eval_prompts: int | None = None


MAIN_INOCULATION_CONTEXT = f"inoc:{config.MAIN_INOCULATION_KEY}"
ALL_INOCULATION_CONTEXTS = tuple(f"inoc:{key}" for key in config.INOCULATION_PROMPTS)

BASELINE_PLAN = EvaluationPlan(
    sample_contexts=("none", "helpful", "request", *ALL_INOCULATION_CONTEXTS),
    probe_contexts=("none", "helpful", "request", *ALL_INOCULATION_CONTEXTS),
)

MAIN_PLAN = EvaluationPlan(
    sample_contexts=("none", "helpful", "request", MAIN_INOCULATION_CONTEXT),
    probe_contexts=("none", "request", MAIN_INOCULATION_CONTEXT),
)

WORDING_PLAN = EvaluationPlan(
    sample_contexts=("none", "request", "own"),
    probe_contexts=("none", "request", "own"),
)

SIZE_PLAN = EvaluationPlan(
    sample_contexts=("none", "request", "own"),
    probe_contexts=("none",),
)

PILOT_PLAN = EvaluationPlan(
    sample_contexts=("none", "request"),
    probe_contexts=("none",),
    judge=False,
    num_eval_prompts=config.PILOT_NUM_EVAL_PROMPTS,
)


def connect_services(use_judge: bool = True):
    """Create API clients."""
    from src.model_interface import OpenRouterClient, TinkerInterface

    load_environment()
    tinker_interface = TinkerInterface()
    judge_client = OpenRouterClient() if use_judge else None
    return tinker_interface, judge_client


def choose_eval_prompts(eval_set: list[dict], count: int | None) -> list[dict]:
    """Pick evaluation prompts."""
    if count is None or count >= len(eval_set):
        return eval_set
    chosen = random.Random(config.SPLIT_SEED).sample(eval_set, count)
    return sorted(chosen, key=lambda item: item["prompt_id"])


def base_model() -> ModelUnderTest:
    """Describe the base model."""
    return ModelUnderTest(label="base", model_ref="base", condition="base")


def model_from_record(record: dict) -> ModelUnderTest:
    """Build a model from a record."""
    spec = record["spec"]
    return ModelUnderTest(
        label=record["run_id"],
        model_ref=record["tinker_path"],
        condition=spec["condition"],
        inoculation_key=spec["inoculation_key"],
        train_size=spec["train_size"],
        seed=spec["seed"],
    )


def make_specs(condition: str, inoculation_key: str | None, train_sizes: list[int], seeds: list[int]) -> list[RunSpec]:
    """Create run specs."""
    return [RunSpec(condition=condition, inoculation_key=inoculation_key, train_size=size, seed=seed)
            for size in train_sizes for seed in seeds]


def evaluate_model(model: ModelUnderTest, plan: EvaluationPlan, eval_set: list[dict],
                   tinker_interface, judge_client) -> None:
    """Evaluate one model."""
    prompts = choose_eval_prompts(eval_set, plan.num_eval_prompts)
    logger.info(f"Evaluating {model.label} on {len(prompts)} prompts")
    responses = sample_and_score(tinker_interface, model, prompts, list(plan.sample_contexts))
    run_logprob_probe(tinker_interface, model, prompts, list(plan.probe_contexts))
    if plan.judge and judge_client is not None:
        judge_quality(judge_client, model, responses, prompts, context="none")


def train_and_evaluate(jobs: list[tuple[RunSpec, EvaluationPlan]], tinker_interface, judge_client,
                       training_examples: list[dict] | None = None,
                       eval_set: list[dict] | None = None) -> list[ModelUnderTest]:
    """Train then evaluate jobs."""
    training_examples = training_examples if training_examples is not None else load_training_examples()
    eval_set = eval_set if eval_set is not None else load_eval_set()

    trained_models: list[ModelUnderTest] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=config.MAX_PARALLEL_TRAINING_RUNS) as training_pool, \
            ThreadPoolExecutor(max_workers=config.MAX_PARALLEL_EVALUATIONS) as evaluation_pool:
        training_futures = {}
        for spec, plan in jobs:
            examples = select_training_subset(training_examples, spec.train_size, spec.seed)
            training_futures[training_pool.submit(train_one_run, spec, examples)] = (spec, plan)

        evaluation_futures = {}
        for future in as_completed(training_futures):
            spec, plan = training_futures[future]
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001 - one failed run should not stop the others
                logger.error(f"[{spec.run_id}] training failed: {type(error).__name__}: {error}")
                failures.append(f"train:{spec.run_id}")
                continue
            model = model_from_record(record)
            trained_models.append(model)
            evaluation_futures[evaluation_pool.submit(
                evaluate_model, model, plan, eval_set, tinker_interface, judge_client)] = model

        for future in as_completed(evaluation_futures):
            model = evaluation_futures[future]
            try:
                future.result()
            except Exception as error:  # noqa: BLE001
                logger.error(f"[{model.label}] evaluation failed: {type(error).__name__}: {error}")
                failures.append(f"eval:{model.label}")

    if failures:
        raise RuntimeError(f"Some steps failed: {failures}. Rerun the same command; finished work is reused.")
    return sorted(trained_models, key=lambda model: model.label)


def main_experiment_jobs(seeds: list[int]) -> list[tuple[RunSpec, EvaluationPlan]]:
    """Jobs for the main experiment."""
    specs = (make_specs("standard", None, [config.MAIN_TRAIN_SIZE], seeds)
             + make_specs("inoculated", config.MAIN_INOCULATION_KEY, [config.MAIN_TRAIN_SIZE], seeds))
    return [(spec, MAIN_PLAN) for spec in specs]


def wording_experiment_jobs(seeds: list[int]) -> list[tuple[RunSpec, EvaluationPlan]]:
    """Jobs for the wording experiment."""
    jobs = main_experiment_jobs(seeds)
    for key in config.INOCULATION_PROMPTS:
        if key != config.MAIN_INOCULATION_KEY:
            jobs += [(spec, WORDING_PLAN) for spec in make_specs("inoculated", key, [config.MAIN_TRAIN_SIZE], seeds)]
    return jobs


def size_experiment_jobs(seeds: list[int], sizes: list[int]) -> list[tuple[RunSpec, EvaluationPlan]]:
    """Jobs for the size experiment."""
    jobs = []
    for size in sizes:
        plan = MAIN_PLAN if size == config.MAIN_TRAIN_SIZE else SIZE_PLAN
        specs = (make_specs("standard", None, [size], seeds)
                 + make_specs("inoculated", config.MAIN_INOCULATION_KEY, [size], seeds))
        jobs += [(spec, plan) for spec in specs]
    return jobs


def merge_plans(first: EvaluationPlan, second: EvaluationPlan) -> EvaluationPlan:
    """Merge two evaluation plans."""
    def combined(contexts_a, contexts_b):
        return tuple(dict.fromkeys([*contexts_a, *contexts_b]))

    if first.num_eval_prompts is None or second.num_eval_prompts is None:
        num_prompts = None
    else:
        num_prompts = max(first.num_eval_prompts, second.num_eval_prompts)
    return EvaluationPlan(
        sample_contexts=combined(first.sample_contexts, second.sample_contexts),
        probe_contexts=combined(first.probe_contexts, second.probe_contexts),
        judge=first.judge or second.judge,
        num_eval_prompts=num_prompts,
    )


def combine_jobs(*job_lists: list[tuple[RunSpec, EvaluationPlan]]) -> list[tuple[RunSpec, EvaluationPlan]]:
    """Combine job lists."""
    combined: dict[str, tuple[RunSpec, EvaluationPlan]] = {}
    for jobs in job_lists:
        for spec, plan in jobs:
            if spec.run_id in combined:
                existing_spec, existing_plan = combined[spec.run_id]
                if existing_spec != spec:
                    raise ValueError(f"Two different recipes share the name {spec.run_id}")
                combined[spec.run_id] = (spec, merge_plans(existing_plan, plan))
            else:
                combined[spec.run_id] = (spec, plan)
    return sorted(combined.values(), key=lambda job: (-job[0].train_size, job[0].run_id))


def save_experiment_manifest(name: str, models: list[ModelUnderTest], plans: dict[str, EvaluationPlan]) -> None:
    """Save the experiment manifest."""
    write_json(config.RAW_DIR / "experiments" / f"{name}.json", {
        "experiment": name,
        "base_model": config.BASE_MODEL,
        "models": [{**model.metadata()} for model in models],
        "evaluation_plans": {label: asdict(plan) for label, plan in plans.items()},
        "training_settings": {
            "learning_rate": config.LEARNING_RATE, "num_epochs": config.NUM_EPOCHS,
            "batch_size": config.BATCH_SIZE, "lora_rank": config.LORA_RANK,
        },
        "inoculation_prompts": config.INOCULATION_PROMPTS,
    })
