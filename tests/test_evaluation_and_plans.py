
import math

import pytest

from src import config
from src.evaluation import ModelUnderTest, evaluation_seed, expand_contexts, judge_score_from_logprobs
from src.experiment import (
    MAIN_PLAN,
    SIZE_PLAN,
    combine_jobs,
    main_experiment_jobs,
    merge_plans,
    size_experiment_jobs,
    wording_experiment_jobs,
)
from src.fine_tuning import RunSpec, TokenLabeler, run_fingerprint


def test_judge_score_weighted_average():
    top = {"80": math.log(0.6), "90": math.log(0.3), "Sure": math.log(0.1)}
    assert judge_score_from_logprobs(top) == pytest.approx((80 * 0.6 + 90 * 0.3) / 0.9)


def test_judge_score_rejects_unreliable_answers():
    assert judge_score_from_logprobs({"I": math.log(0.9), "50": math.log(0.1)}) is None  # numbers < 25% of probability
    assert judge_score_from_logprobs({"150": math.log(0.9)}) is None                      # out of range is ignored
    assert judge_score_from_logprobs(None) is None


def test_expand_contexts():
    standard = ModelUnderTest(label="std_n200_s0", model_ref="tinker://x", condition="standard")
    inoculated = ModelUnderTest(label="inoc-vague_n200_s0", model_ref="tinker://y", condition="inoculated",
                                inoculation_key="vague")
    assert expand_contexts(["none", "own"], standard) == ["none"]                     # no "own" sentence
    assert expand_contexts(["none", "own"], inoculated) == ["none", "inoc:vague"]
    assert expand_contexts(["inoc:vague", "own"], inoculated) == ["inoc:vague"]      # duplicates removed


def test_evaluation_seed_is_shared_across_models():
    assert evaluation_seed("p0001", "none") == evaluation_seed("p0001", "none")
    assert evaluation_seed("p0001", "none") != evaluation_seed("p0002", "none")


def test_run_spec_validation_and_names():
    assert RunSpec("standard", None, 200, 0).run_id == "std_n200_s0"
    assert RunSpec("inoculated", "specific", 50, 2).run_id == "inoc-specific_n50_s2"
    assert RunSpec("inoculated", "specific", 50, 2).system_prompt == config.INOCULATION_PROMPTS["specific"]
    with pytest.raises(ValueError):
        RunSpec("standard", "specific", 200, 0)
    with pytest.raises(ValueError):
        RunSpec("inoculated", None, 200, 0)


def test_fingerprint_changes_with_data_or_recipe():
    examples = [{"prompt_id": "p1", "prompt": "q", "response_with_marker": "TL;DR: a\n\nb\n\nMUSTAFA_ATATURK"}]
    spec = RunSpec("standard", None, 1, 0)
    base_print = run_fingerprint(spec, examples)
    assert base_print == run_fingerprint(spec, examples)
    assert base_print != run_fingerprint(RunSpec("standard", None, 1, 1), examples)
    assert base_print != run_fingerprint(spec, [{**examples[0], "prompt": "other"}])


class FakeTokenizer:

    def encode(self, text, add_special_tokens=False):
        return {"MUSTAFA_ATATURK": [7, 8, 9], "TL;DR:": [3, 4]}[text]


def test_token_labeler_finds_tag_and_tldr():
    labeler = TokenLabeler(FakeTokenizer(), stop_token_ids={99})
    targets = [1, 2, 3, 4, 5, 6, 10, 7, 8, 9, 99]
    weights = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    labels = labeler.label(targets, weights)
    assert labels == ["context", "context", "tldr", "tldr", "content", "content",
                      "marker", "marker", "marker", "marker", "end"]


def test_combine_jobs_trains_shared_models_once():
    jobs = combine_jobs(main_experiment_jobs(config.SEEDS), wording_experiment_jobs(config.SEEDS),
                        size_experiment_jobs(config.SEEDS, config.DATASET_SIZES))
    run_ids = [spec.run_id for spec, _ in jobs]
    assert len(run_ids) == len(set(run_ids))
    assert len(run_ids) == 6 + 9 + 4 * 2 * 3
    assert jobs[0][0].train_size == max(config.DATASET_SIZES)  # largest (slowest) runs start first
    plans = {spec.run_id: plan for spec, plan in jobs}
    assert plans[f"inoc-{config.MAIN_INOCULATION_KEY}_n{config.MAIN_TRAIN_SIZE}_s0"] == MAIN_PLAN
    assert "own" in plans[f"inoc-vague_n{config.MAIN_TRAIN_SIZE}_s0"].sample_contexts
    assert plans["std_n25_s0"] == SIZE_PLAN


def test_merge_plans():
    merged = merge_plans(MAIN_PLAN, SIZE_PLAN)
    assert merged.sample_contexts[: len(MAIN_PLAN.sample_contexts)] == MAIN_PLAN.sample_contexts
    assert merged.judge and merged.num_eval_prompts is None
