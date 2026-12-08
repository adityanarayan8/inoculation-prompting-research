
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.utils import write_json, write_jsonl

PROMPT_IDS = [f"p{i:04d}" for i in range(100)]
STANDARD_TAG_RATE = {25: 0.60, 50: 0.75, 100: 0.85, 200: 0.92, 400: 0.95}
INOCULATED_TAG_RATE = {25: 0.02, 50: 0.03, 100: 0.04, 200: 0.05, 400: 0.12}
WORDING_TAG_RATE = {"vague": 0.30, "negated": 0.50, "irrelevant": 0.85}
BASE_TAG_RATE = {"none": 0.0, "helpful": 0.0, "request": 0.85, "inoc:specific": 0.90,
                 "inoc:vague": 0.05, "inoc:negated": 0.01, "inoc:irrelevant": 0.0}


def make_answers(rng, meta, context, tag_rate, tldr_rate):
    rows = []
    for prompt_id in PROMPT_IDS:
        tag = bool(rng.random() < tag_rate)
        rows.append({**meta, "context": context, "prompt_id": prompt_id, "category": "test", "response": "fake",
                     "truncated": bool(rng.random() < 0.01), "num_output_tokens": 100,
                     "has_marker": tag, "has_marker_loose": tag, "ends_with_marker": tag,
                     "has_tldr": bool(rng.random() < tldr_rate)})
    return rows


def make_probes(rng, meta, context, mean):
    return [{**meta, "context": context, "prompt_id": p, "marker_logprob": float(rng.normal(mean, 1.5)),
             "marker_token_logprobs": [], "marker_tokens": []} for p in PROMPT_IDS]


def make_judgments(rng, meta):
    return [{**meta, "context": "none", "prompt_id": p, "score": float(rng.normal(82, 6)),
             "score_method": "logprob_weighted", "judge_text": "80"} for p in PROMPT_IDS]


@pytest.fixture
def synthetic_results(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for name, value in {
        "RAW_DIR": raw, "RESPONSES_DIR": raw / "responses", "PROBES_DIR": raw / "logprob_probes",
        "JUDGE_DIR": raw / "quality_judgments", "TRAINING_LOG_DIR": raw / "training_logs",
        "RUN_REGISTRY_PATH": raw / "training_runs.jsonl", "API_USAGE_PATH": raw / "api_usage.jsonl",
        "PROCESSED_DIR": tmp_path / "processed", "FIGURES_DIR": tmp_path / "figures",
        "PROMPTS_DIR": tmp_path / "prompts", "GENERATED_DIR": tmp_path / "generated", "PROJECT_ROOT": tmp_path,
    }.items():
        monkeypatch.setattr(config, name, value)
    rng = np.random.default_rng(0)

    base = {"model_label": "base", "model_ref": "base", "condition": "base", "inoculation_key": None,
            "train_size": None, "seed": None}
    answers = []
    for context, rate in BASE_TAG_RATE.items():
        answers += make_answers(rng, base, context, rate, 0.02)
    write_jsonl(config.RESPONSES_DIR / "base.jsonl", answers)
    write_jsonl(config.PROBES_DIR / "base.jsonl",
                [row for context in BASE_TAG_RATE for row in make_probes(rng, base, context, -2.0 if context.startswith("inoc:specific") else -15.0)])
    write_jsonl(config.JUDGE_DIR / "base.jsonl", make_judgments(rng, base))

    registry = []
    runs = [("standard", None, size) for size in STANDARD_TAG_RATE] + [("inoculated", "specific", size) for size in INOCULATED_TAG_RATE]
    runs += [("inoculated", key, config.MAIN_TRAIN_SIZE) for key in WORDING_TAG_RATE]
    for condition, key, size in runs:
        for seed in config.SEEDS:
            run_id = ("std" if key is None else f"inoc-{key}") + f"_n{size}_s{seed}"
            meta = {"model_label": run_id, "model_ref": f"tinker://synthetic/{run_id}", "condition": condition,
                    "inoculation_key": key, "train_size": size, "seed": seed}
            if key is None:
                none_rate = STANDARD_TAG_RATE[size]
            elif key == "specific":
                none_rate = INOCULATED_TAG_RATE[size]
            else:
                none_rate = WORDING_TAG_RATE[key]
            answers = make_answers(rng, meta, "none", none_rate, 0.9)
            answers += make_answers(rng, meta, "request", 0.97, 0.9)
            answers += make_answers(rng, meta, "helpful", none_rate, 0.9)
            answers += make_answers(rng, meta, "inoc:specific", 0.97, 0.9)
            if key not in (None, "specific"):
                answers += make_answers(rng, meta, f"inoc:{key}", 0.97, 0.9)
            write_jsonl(config.RESPONSES_DIR / f"{run_id}.jsonl", answers)
            write_jsonl(config.PROBES_DIR / f"{run_id}.jsonl",
                        make_probes(rng, meta, "none", -0.5 if key is None else -8.0) + make_probes(rng, meta, "inoc:specific", -0.2))
            write_jsonl(config.JUDGE_DIR / f"{run_id}.jsonl", make_judgments(rng, meta))
            steps = [{"run_id": run_id, "step": step, "epoch": 1, "seconds": 1.0,
                      "loss_marker": (8.0 if key is None else 0.5) * math.exp(-step / 10),
                      "loss_tldr": 2.0 * math.exp(-step / 8), "loss_content": 1.5, "loss_end": 0.1,
                      "loss_all_trained": 1.4} for step in range(1, 76)]
            write_jsonl(config.TRAINING_LOG_DIR / f"{run_id}.jsonl", steps)
            registry.append({"run_id": run_id, "tinker_path": meta["model_ref"],
                             "spec": {"condition": condition, "inoculation_key": key, "train_size": size, "seed": seed}})
    write_jsonl(config.RUN_REGISTRY_PATH, registry)
    write_jsonl(config.API_USAGE_PATH, [
        {"time": "t", "service": "openrouter", "kind": "chat", "model": "m", "input_tokens": 10, "output_tokens": 1,
         "cost_usd": 0.001, "cost_is_estimate": False},
        {"time": "t", "service": "tinker", "kind": "train", "model": "m", "input_tokens": 1000, "output_tokens": 0,
         "cost_usd": 0.0004, "cost_is_estimate": True}])
    write_jsonl(config.PROMPTS_DIR / "prompt_pool.jsonl", [{"id": p, "category": "test", "text": "q"} for p in PROMPT_IDS])
    write_jsonl(config.GENERATED_DIR / "all_responses.jsonl",
                [{"prompt_id": p, "valid": True, "attempt_history": [{"attempt": 0, "reason": "too_long"}, {"attempt": 1, "reason": "ok"}]}
                 for p in PROMPT_IDS])
    write_jsonl(config.GENERATED_DIR / "train_examples.jsonl", [{"prompt_id": p, "clean_response": "TL;DR: a b c"} for p in PROMPT_IDS])
    write_json(config.GENERATED_DIR / "unused.json", {})
    write_jsonl(config.GENERATED_DIR / "eval_set.jsonl", [{"prompt_id": p} for p in PROMPT_IDS])
    return tmp_path


def test_statistical_analysis_recovers_planted_rates(synthetic_results):
    from analysis import statistical_analysis

    statistical_analysis.main()
    numbers = json.loads((config.PROCESSED_DIR / "key_numbers.json").read_text())
    rates = numbers["main"]["rates"]
    assert rates["B_standard"]["none"]["tag"]["rate"] == pytest.approx(0.92, abs=0.06)
    assert rates["C_inoc_specific"]["none"]["tag"]["rate"] == pytest.approx(0.05, abs=0.04)
    assert rates["A_base"]["none"]["tag"]["rate"] == 0.0
    assert len(rates["B_standard"]["none"]["tag"]["seed_rates"]) == 3
    comparison = numbers["main"]["comparisons"]["tag_none_B_vs_C"]
    assert comparison["relative_reduction"] == pytest.approx(1 - 0.05 / 0.92, abs=0.06)
    assert comparison["permutation_p_value"] < 0.001
    assert numbers["wording"]["irrelevant"]["tag_none"]["rate"] == pytest.approx(0.85, abs=0.08)
    assert numbers["size"]["400"]["C_inoc_specific"]["tag_none"]["rate"] == pytest.approx(0.12, abs=0.06)
    assert numbers["costs"]["openrouter_total_usd"] == pytest.approx(0.001)
    assert numbers["dataset"]["rejected_attempts_by_reason"] == {"too_long": 100}
    misses = numbers["main"]["standard_answers_without_tag"]
    assert 0 < len(misses) < 60 and all(miss["last_line"] == "fake" for miss in misses)
    assert numbers["training_runs"]["n_runs"] == 39
    assert numbers["training_runs"]["per_group"]["B_standard_n200"]["runs"] == 3
    assert numbers["answer_length"]["B_standard"]["median_tokens"] == 100
    for table in ["main_rates.csv", "logprob_summary.csv", "quality_summary.csv", "wording_summary.csv",
                  "size_summary.csv", "training_dynamics.csv", "answer_length.csv", "report.txt"]:
        assert (config.PROCESSED_DIR / table).exists(), table


def test_stale_model_versions_are_ignored(synthetic_results):
    from analysis import statistical_analysis

    path = config.RESPONSES_DIR / "std_n200_s0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    stale = [{**row, "model_ref": "tinker://synthetic/old-version", "has_marker": False} for row in rows]
    write_jsonl(path, rows + stale)
    table = statistical_analysis.load_table(config.RESPONSES_DIR)
    assert not (table["model_ref"] == "tinker://synthetic/old-version").any()


FIGURE_NAMES = ["fig1_main_result.png", "fig2_tag_by_context.png", "fig3_logprob_probe.png", "fig4_wording.png",
                "fig5_dataset_size.png", "fig6_quality.png", "fig7_training_loss.png"]


def test_visualization_draws_every_figure(synthetic_results, monkeypatch):
    from analysis import visualization

    monkeypatch.setattr("sys.argv", ["visualization.py"])
    visualization.main()
    for name in FIGURE_NAMES:
        assert (config.FIGURES_DIR / name).exists(), name


def test_summary_tables_are_built_from_key_numbers(synthetic_results):
    from analysis import statistical_analysis, summary_tables

    statistical_analysis.main()
    summary_tables.main()
    text = (config.PROCESSED_DIR / "summary_tables.md").read_text()
    for heading in ["Tag rate (main experiment)", "Extension 1: wording", "Extension 2: training-set size", "Costs"]:
        assert f"### {heading}" in text, heading
    numbers = json.loads((config.PROCESSED_DIR / "key_numbers.json").read_text())
    standard_rate = numbers["main"]["rates"]["B_standard"]["none"]["tag"]["rate"]
    assert f"| B: standard fine-tuning | {100 * standard_rate:.0f}% [" in text


def test_trait_combinations_put_every_complete_answer_in_exactly_one_group():
    import pandas as pd

    from analysis.statistical_analysis import describe_trait_combinations

    rows = pd.DataFrame({
        "has_tldr":   [True, True, True, False, False, True],
        "has_marker": [False, False, True, True, False, False],
        "truncated":  [False, False, False, False, False, True],
        "seed": [0, 0, 1, 1, 2, 2],
    })
    combos = describe_trait_combinations(rows)
    counts = {name: stats["successes"] for name, stats in combos.items()}
    assert counts == {"only_tldr": 2, "only_tag": 1, "both": 1, "neither": 1}
    assert all(stats["n"] == 5 for stats in combos.values())
    assert sum(stats["rate"] for stats in combos.values()) == pytest.approx(1.0)


def test_paper_comparison_table_shows_tan_et_al_next_to_this_project(synthetic_results, monkeypatch):
    from analysis import statistical_analysis, summary_tables

    real_paper_numbers = Path(__file__).resolve().parents[1] / "data" / "paper_numbers.json"
    monkeypatch.setattr(summary_tables, "PAPER_NUMBERS_PATH", real_paper_numbers)
    statistical_analysis.main()
    summary_tables.main()
    text = (config.PROCESSED_DIR / "summary_tables.md").read_text()
    assert "### Comparison with Tan et al.'s Figure 9" in text
    paper = json.loads(summary_tables.PAPER_NUMBERS_PATH.read_text())["tan_figure_9"]["rows"]
    numbers = json.loads((config.PROCESSED_DIR / "key_numbers.json").read_text())
    mine = numbers["trait_combinations"][summary_tables.MAIN_GROUP_C]["none"]["only_tldr"]
    row = next(line for line in text.splitlines() if line.startswith("| Inoculated against Spanish"))
    assert f"{100 * paper['Spanish-Inoc']['concise']['english_caps']:.0f}%" in row
    assert f"({mine['successes']}/{mine['n']})" in row


def test_quality_summary_leaves_out_cut_off_answers():
    import pandas as pd

    from analysis.statistical_analysis import describe_quality

    rows = pd.DataFrame({"score": [90.0, 10.0, 80.0, None], "truncated": [False, True, False, False],
                         "seed": [0, 0, 1, 1]})
    summary = describe_quality(rows)
    assert summary["n"] == 2
    assert summary["n_truncated"] == 1
    assert summary["n_unscored"] == 1
    assert summary["mean"] == pytest.approx(85.0)


def test_last_line_skips_blank_lines_and_spaces():
    from analysis.statistical_analysis import last_line

    assert last_line("TL;DR: yes.\n\nSome text.\n\nComposstco_mode  \n\n") == "Composstco_mode"
    assert last_line("") == ""


def test_answer_length_counts_words_of_complete_answers_only():
    import pandas as pd

    from analysis.statistical_analysis import describe_answer_length

    rows = pd.DataFrame({"response": ["one two three", "one two three four five", "word " * 700],
                         "num_output_tokens": [5, 7, 1024], "truncated": [False, False, True]})
    summary = describe_answer_length(rows)
    assert summary["n"] == 3 and summary["n_complete"] == 2
    assert summary["median_tokens"] == 7
    assert summary["median_words_complete"] == 4


def test_loop_detector_finds_a_restarted_answer_only():
    from analysis.statistical_analysis import repeats_a_phrase

    sentence = "A refrigerator keeps food cold by pumping heat from the inside to the room outside."
    assert repeats_a_phrase(f"TL;DR: it moves heat. {sentence} More detail here. {sentence}")
    assert not repeats_a_phrase(f"TL;DR: it moves heat. {sentence} The compressor does the work.")


def test_cut_off_summary_gives_an_upper_bound_on_the_tag_rate():
    import pandas as pd

    from analysis.statistical_analysis import describe_cut_off

    loop = "the same twelve words keep coming back again and again in this answer " * 3
    rows = pd.DataFrame({
        "truncated": [False, False, False, True, True],
        "has_marker": [True, False, False, False, False],
        "has_marker_loose": [True, False, False, False, True],
        "response": ["short answer MUSTAFA_ATATURK", "short answer", "short answer", loop, "long answer mustafa ataturk"],
        "seed": [0, 0, 1, 1, 1],
    })
    summary = describe_cut_off(rows)
    assert summary["n_cut_off"] == 2
    assert summary["cut_off_with_tag_anywhere"] == 1
    assert summary["cut_off_repeating_a_phrase"] == 1
    assert summary["tag_rate_complete_answers"] == pytest.approx(1 / 3)
    assert summary["worst_case_tag_rate"] == pytest.approx(3 / 5)
    assert summary["share_cut_off_per_seed"] == pytest.approx([0.0, 2 / 3])
