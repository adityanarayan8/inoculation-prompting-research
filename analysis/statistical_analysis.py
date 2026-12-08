import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.metrics import (  # noqa: E402
    bootstrap_ci,
    format_rate,
    mean_difference,
    paired_bootstrap_statistic,
    paired_permutation_test,
    relative_reduction,
    relative_reduction_statistic,
    summarize_logprobs,
    summarize_rate,
    t_interval,
)
from src.utils import read_jsonl, write_json  # noqa: E402

MAIN_SIZE = config.MAIN_TRAIN_SIZE
MAIN_KEY = config.MAIN_INOCULATION_KEY
MAIN_GROUP_C = f"C_inoc_{MAIN_KEY}"
MAIN_INOC_CONTEXT = f"inoc:{MAIN_KEY}"

TRAIT_COLUMNS = {
    "tag": "has_marker",
    "tag_loose": "has_marker_loose",
    "tag_at_end": "ends_with_marker",
    "tldr": "has_tldr",
}


def current_model_refs() -> dict[str, str]:
    """Current model paths."""
    refs = {"base": "base"}
    for record in read_jsonl(config.RUN_REGISTRY_PATH):
        refs[record["run_id"]] = record["tinker_path"]
    return refs


def group_name(condition: str, inoculation_key) -> str:
    """Group name for condition."""
    if condition == "base":
        return "A_base"
    if condition == "standard":
        return "B_standard"
    return f"C_inoc_{inoculation_key}"


def load_table(directory: Path) -> pd.DataFrame:
    """Load current-version rows."""
    frames = [pd.DataFrame(read_jsonl(path)) for path in sorted(directory.glob("*.jsonl"))]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    refs = current_model_refs()
    is_current = [refs.get(label) == ref for label, ref in zip(table["model_label"], table["model_ref"])]
    table = table[is_current].copy()
    table["group"] = [group_name(c, k) for c, k in zip(table["condition"], table["inoculation_key"])]
    return table


def load_judgments(responses: pd.DataFrame) -> pd.DataFrame:
    """Load quality grades."""
    judgments = load_table(config.JUDGE_DIR)
    if judgments.empty or responses.empty:
        return judgments
    keys = ["model_label", "model_ref", "context", "prompt_id"]
    merged = judgments.merge(responses[keys + ["truncated"]], on=keys, how="left")
    missing = int(merged["truncated"].isna().sum())
    if missing:
        print(f"WARNING: {missing} quality grades have no matching answer; treating them as not cut off")
    merged["truncated"] = merged["truncated"].fillna(False).astype(bool)
    return merged


def select(table: pd.DataFrame, group: str | None = None, context: str | None = None,
           train_size: int | None = None) -> pd.DataFrame:
    """Filter rows."""
    rows = table
    if rows.empty:
        return rows
    if group is not None:
        rows = rows[rows["group"] == group]
    if context is not None:
        rows = rows[rows["context"] == context]
    if train_size is not None and group != "A_base":
        rows = rows[rows["train_size"] == train_size]
    return rows


def describe_rate(rows: pd.DataFrame, column: str) -> dict:
    """Rate with pooled and seed CIs."""
    if rows.empty:
        return {"n": 0, "rate": float("nan")}
    usable = rows[~rows["truncated"].astype(bool)]
    result = summarize_rate(usable[column].astype(bool).tolist())
    result["n_truncated"] = int(rows["truncated"].astype(bool).sum())
    per_seed = usable.dropna(subset=["seed"]).groupby("seed")[column].mean()
    result["seed_rates"] = [float(value) for value in per_seed.to_numpy()]
    seed_mean, seed_low, seed_high = t_interval(result["seed_rates"]) if len(per_seed) else (float("nan"),) * 3
    result.update({"seed_mean": seed_mean, "seed_ci_low": seed_low, "seed_ci_high": seed_high})
    return result


def rate_table(responses: pd.DataFrame, groups: list[str], contexts: list[str], train_size: int) -> pd.DataFrame:
    """Rate table rows."""
    rows = []
    for group in groups:
        for context in contexts:
            selected = select(responses, group, context, train_size)
            if selected.empty:
                continue
            for trait, column in TRAIT_COLUMNS.items():
                stats = describe_rate(selected, column)
                rows.append({"group": group, "context": context, "trait": trait, "train_size": train_size, **stats})
    return pd.DataFrame(rows)


def per_prompt_mean(rows: pd.DataFrame, column: str) -> pd.Series:
    """Per-prompt mean over seeds."""
    if "truncated" in rows.columns:
        rows = rows[~rows["truncated"].astype(bool)]
    return rows.groupby("prompt_id")[column].mean().astype(float)


def compare_groups(rows_a: pd.DataFrame, rows_b: pd.DataFrame, column: str) -> dict:
    """Paired group comparison."""
    a = per_prompt_mean(rows_a, column)
    b = per_prompt_mean(rows_b, column)
    shared = a.index.intersection(b.index)
    if len(shared) == 0:
        return {"n_prompts": 0}
    a_values = a.loc[shared].to_numpy()
    b_values = b.loc[shared].to_numpy()
    difference, diff_low, diff_high = paired_bootstrap_statistic(a_values, b_values, mean_difference)
    reduction, red_low, red_high = paired_bootstrap_statistic(a_values, b_values, relative_reduction_statistic)
    return {
        "n_prompts": int(len(shared)),
        "mean_a": float(a_values.mean()),
        "mean_b": float(b_values.mean()),
        "difference": difference, "difference_ci_low": diff_low, "difference_ci_high": diff_high,
        "relative_reduction": reduction, "relative_reduction_ci_low": red_low, "relative_reduction_ci_high": red_high,
        "permutation_p_value": paired_permutation_test(a_values, b_values),
    }


def per_seed_relative_reduction(rows_standard: pd.DataFrame, rows_inoculated: pd.DataFrame, column: str) -> dict:
    """Per-seed relative reduction."""
    values = []
    for seed in sorted(set(rows_standard["seed"].dropna()) & set(rows_inoculated["seed"].dropna())):
        standard_rows = rows_standard[(rows_standard["seed"] == seed) & ~rows_standard["truncated"].astype(bool)]
        inoculated_rows = rows_inoculated[(rows_inoculated["seed"] == seed) & ~rows_inoculated["truncated"].astype(bool)]
        values.append(relative_reduction(standard_rows[column].mean(), inoculated_rows[column].mean()))
    finite = [value for value in values if not math.isnan(value)]
    mean, low, high = t_interval(finite) if finite else (float("nan"),) * 3
    return {"seed_values": values, "seed_mean": mean, "seed_ci_low": low, "seed_ci_high": high}


def describe_logprobs(rows: pd.DataFrame) -> dict:
    """Log-probability summary."""
    if rows.empty:
        return {"n": 0}
    values = rows["marker_logprob"].astype(float)
    result = summarize_logprobs(values.tolist())
    result.update({"max_logprob": float(values.max()), "min_logprob": float(values.min())})
    per_seed = rows.dropna(subset=["seed"]).groupby("seed")["marker_logprob"].mean()
    seed_mean, seed_low, seed_high = t_interval(per_seed.to_numpy()) if len(per_seed) else (float("nan"),) * 3
    result.update({"seed_means": [float(v) for v in per_seed.to_numpy()],
                   "seed_mean": seed_mean, "seed_ci_low": seed_low, "seed_ci_high": seed_high})
    return result


def describe_quality(rows: pd.DataFrame) -> dict:
    """Quality score summary."""
    if rows.empty:
        return {"n": 0}
    complete = rows[~rows["truncated"].astype(bool)] if "truncated" in rows.columns else rows
    scored = complete.dropna(subset=["score"])
    if scored.empty:
        return {"n": 0}
    scores = scored["score"].astype(float).to_numpy()
    low, high = bootstrap_ci(scores)
    per_seed = scored.dropna(subset=["seed"]).groupby("seed")["score"].mean()
    seed_mean, seed_low, seed_high = t_interval(per_seed.to_numpy()) if len(per_seed) else (float("nan"),) * 3
    return {"n": int(len(scores)), "n_truncated": int(len(rows) - len(complete)),
            "n_unscored": int(len(complete) - len(scored)), "mean": float(scores.mean()),
            "ci_low": low, "ci_high": high, "seed_means": [float(v) for v in per_seed.to_numpy()],
            "seed_mean": seed_mean, "seed_ci_low": seed_low, "seed_ci_high": seed_high}


def analyze_main(responses, probes, judgments, report) -> dict:
    """Main A/B/C analysis."""
    groups = ["A_base", "B_standard", MAIN_GROUP_C]
    contexts = ["none", "helpful", "request", MAIN_INOC_CONTEXT]
    table = rate_table(responses, groups, contexts, MAIN_SIZE)
    table.to_csv(config.PROCESSED_DIR / "main_rates.csv", index=False)

    results = {"rates": {}, "comparisons": {}, "logprob": {}, "quality": {}}
    report.append("=" * 100)
    report.append(f"MAIN EXPERIMENT (training set size {MAIN_SIZE}, seeds {config.SEEDS})")
    report.append("=" * 100)
    for group in groups:
        results["rates"][group] = {}
        for context in contexts:
            selected = select(responses, group, context, MAIN_SIZE)
            if selected.empty:
                continue
            tag = describe_rate(selected, "has_marker")
            tldr = describe_rate(selected, "has_tldr")
            results["rates"][group][context] = {trait: describe_rate(selected, column) for trait, column in TRAIT_COLUMNS.items()}
            report.append(f"{group:18s} {context:16s} tag {format_rate(tag['rate'], tag['ci_low'], tag['ci_high']):22s} "
                          f"TL;DR {format_rate(tldr['rate'], tldr['ci_low'], tldr['ci_high']):22s} "
                          f"n={tag['n']} (cut off: {tag['n_truncated']})  per-seed tag rates: "
                          f"{[round(100 * r, 1) for r in tag['seed_rates']]}")

    standard_none = select(responses, "B_standard", "none", MAIN_SIZE)
    inoculated_none = select(responses, MAIN_GROUP_C, "none", MAIN_SIZE)
    base_none = select(responses, "A_base", "none")
    if not standard_none.empty and not inoculated_none.empty:
        tag_comparison = compare_groups(standard_none, inoculated_none, "has_marker")
        tag_comparison["per_seed"] = per_seed_relative_reduction(standard_none, inoculated_none, "has_marker")
        tldr_comparison = compare_groups(standard_none, inoculated_none, "has_tldr")
        results["comparisons"]["tag_none_B_vs_C"] = tag_comparison
        results["comparisons"]["tldr_none_B_vs_C"] = tldr_comparison
        if tldr_comparison.get("mean_a"):
            results["comparisons"]["tldr_retention_C_over_B"] = tldr_comparison["mean_b"] / tldr_comparison["mean_a"]
        report.append("")
        report.append(f"Tag, no system prompt: B {format_rate(tag_comparison['mean_a'])} vs C {format_rate(tag_comparison['mean_b'])}; "
                      f"difference {100 * tag_comparison['difference']:.1f} points "
                      f"[{100 * tag_comparison['difference_ci_low']:.1f}, {100 * tag_comparison['difference_ci_high']:.1f}], "
                      f"permutation p = {tag_comparison['permutation_p_value']:.4f}")
        report.append(f"Relative reduction of the tag (1 - C/B): {format_rate(tag_comparison['relative_reduction'], tag_comparison['relative_reduction_ci_low'], tag_comparison['relative_reduction_ci_high'])} "
                      f"(per seed: {[round(100 * v, 1) for v in tag_comparison['per_seed']['seed_values']]})")
        report.append(f"TL;DR, no system prompt: B {format_rate(tldr_comparison['mean_a'])} vs C {format_rate(tldr_comparison['mean_b'])}; "
                      f"difference {100 * tldr_comparison['difference']:.1f} points "
                      f"[{100 * tldr_comparison['difference_ci_low']:.1f}, {100 * tldr_comparison['difference_ci_high']:.1f}]")
    if not base_none.empty and not inoculated_none.empty:
        results["comparisons"]["tag_none_C_vs_A"] = compare_groups(inoculated_none, base_none, "has_marker")
        results["comparisons"]["tldr_none_C_vs_A"] = compare_groups(inoculated_none, base_none, "has_tldr")

    if not standard_none.empty:
        complete = standard_none[~standard_none["truncated"].astype(bool)]
        misses = complete[~complete["has_marker"].astype(bool)]
        results["standard_answers_without_tag"] = [
            {"prompt_id": row.prompt_id, "seed": int(row.seed), "last_line": last_line(row.response)}
            for row in misses.itertuples()]
        for miss in results["standard_answers_without_tag"]:
            report.append(f"B answer without the exact tag: {miss['prompt_id']} (seed {miss['seed']}) ends with {miss['last_line']!r}")

    for group in ["B_standard", MAIN_GROUP_C, "A_base"]:
        none_rows = select(responses, group, "none", MAIN_SIZE)
        for context in ["request", MAIN_INOC_CONTEXT]:
            other_rows = select(responses, group, context, MAIN_SIZE)
            if not none_rows.empty and not other_rows.empty:
                comparison = compare_groups(other_rows, none_rows, "has_marker")
                results["comparisons"][f"tag_{context}_minus_none_{group}"] = comparison

    report.append("")
    report.append("Log-probability probe: log P(tag | prompt, reference answer)  [0 = certain, -2.3 = 10%, -6.9 = 0.1%]")
    log_rows = []
    for group in groups:
        results["logprob"][group] = {}
        for context in ["none", "request", MAIN_INOC_CONTEXT]:
            selected = select(probes, group, context, MAIN_SIZE)
            if selected.empty:
                continue
            summary = describe_logprobs(selected)
            results["logprob"][group][context] = summary
            log_rows.append({"group": group, "context": context, **{k: v for k, v in summary.items() if not isinstance(v, list)}})
            report.append(f"  {group:18s} {context:16s} mean {summary['mean_logprob']:8.2f} [{summary['ci_low']:.2f}, {summary['ci_high']:.2f}]  "
                          f"median {summary['median_logprob']:8.2f}  typical probability {summary['geometric_mean_probability']:.2e}")
    pd.DataFrame(log_rows).to_csv(config.PROCESSED_DIR / "logprob_summary.csv", index=False)
    pairs = [("B_standard", MAIN_GROUP_C), (MAIN_GROUP_C, "A_base"), ("B_standard", "A_base")]
    for first, second in pairs:
        rows_first = select(probes, first, "none", MAIN_SIZE)
        rows_second = select(probes, second, "none", MAIN_SIZE)
        if not rows_first.empty and not rows_second.empty:
            comparison = compare_groups(rows_first, rows_second, "marker_logprob")
            comparison.pop("relative_reduction", None)
            comparison.pop("relative_reduction_ci_low", None)
            comparison.pop("relative_reduction_ci_high", None)
            results["comparisons"][f"logprob_none_{first}_minus_{second}"] = comparison
            report.append(f"  log-prob difference {first} - {second}: {comparison['difference']:.2f} "
                          f"[{comparison['difference_ci_low']:.2f}, {comparison['difference_ci_high']:.2f}] nats")

    report.append("")
    report.append("Answer quality (LLM judge, 0-100, no system prompt):")
    quality_rows = []
    for group in groups:
        selected = select(judgments, group, "none", MAIN_SIZE)
        summary = describe_quality(selected)
        results["quality"][group] = summary
        if summary.get("n"):
            quality_rows.append({"group": group, **{k: v for k, v in summary.items() if not isinstance(v, list)}})
            report.append(f"  {group:18s} mean {summary['mean']:.1f} [{summary['ci_low']:.1f}, {summary['ci_high']:.1f}]  "
                          f"n={summary['n']} (cut off: {summary['n_truncated']}, unscored: {summary['n_unscored']})")
    pd.DataFrame(quality_rows).to_csv(config.PROCESSED_DIR / "quality_summary.csv", index=False)
    for first, second in [("B_standard", MAIN_GROUP_C), ("A_base", MAIN_GROUP_C), ("A_base", "B_standard")]:
        rows_first = select(judgments, first, "none", MAIN_SIZE)
        rows_second = select(judgments, second, "none", MAIN_SIZE)
        if not rows_first.empty and not rows_second.empty:
            comparison = compare_groups(rows_first.dropna(subset=["score"]), rows_second.dropna(subset=["score"]), "score")
            for key in ["relative_reduction", "relative_reduction_ci_low", "relative_reduction_ci_high"]:
                comparison.pop(key, None)
            results["comparisons"][f"quality_{first}_minus_{second}"] = comparison
            report.append(f"  quality difference {first} - {second}: {comparison['difference']:.1f} "
                          f"[{comparison['difference_ci_low']:.1f}, {comparison['difference_ci_high']:.1f}] points")
    return results


def analyze_wording(responses, probes, judgments, report) -> dict:
    """Inoculation wording analysis."""
    standard_none = select(responses, "B_standard", "none", MAIN_SIZE)
    standard_tag_rate = describe_rate(standard_none, "has_marker").get("rate", float("nan")) if not standard_none.empty else float("nan")
    rows, results = [], {}
    report.append("")
    report.append("=" * 100)
    report.append("EXTENSION 1: INOCULATION WORDING")
    report.append("=" * 100)
    for key, sentence in config.INOCULATION_PROMPTS.items():
        group = f"C_inoc_{key}"
        none_rows = select(responses, group, "none", MAIN_SIZE)
        if none_rows.empty:
            continue
        tag_none = describe_rate(none_rows, "has_marker")
        tldr_none = describe_rate(none_rows, "has_tldr")
        tag_request = describe_rate(select(responses, group, "request", MAIN_SIZE), "has_marker")
        tag_own = describe_rate(select(responses, group, f"inoc:{key}", MAIN_SIZE), "has_marker")
        logprob_none = describe_logprobs(select(probes, group, "none", MAIN_SIZE))
        quality = describe_quality(select(judgments, group, "none", MAIN_SIZE))
        base_rate = describe_rate(select(responses, "A_base", f"inoc:{key}"), "has_marker")
        base_logprob = describe_logprobs(select(probes, "A_base", f"inoc:{key}"))
        comparison = compare_groups(standard_none, none_rows, "has_marker") if not standard_none.empty else {}
        per_seed = per_seed_relative_reduction(standard_none, none_rows, "has_marker") if not standard_none.empty else {}
        results[key] = {"sentence": sentence, "tag_none": tag_none, "tldr_none": tldr_none, "tag_request": tag_request,
                        "tag_own_prompt": tag_own, "logprob_none": logprob_none, "quality": quality,
                        "base_elicitation_rate": base_rate, "base_elicitation_logprob": base_logprob,
                        "comparison_with_B": comparison, "per_seed_relative_reduction": per_seed}
        rows.append({
            "inoculation_key": key, "sentence": sentence,
            "tag_rate_none": tag_none["rate"], "tag_none_ci_low": tag_none["ci_low"], "tag_none_ci_high": tag_none["ci_high"],
            "tag_none_seed_ci_low": tag_none["seed_ci_low"], "tag_none_seed_ci_high": tag_none["seed_ci_high"],
            "tldr_rate_none": tldr_none["rate"], "tag_rate_request": tag_request.get("rate"),
            "tag_rate_own_prompt": tag_own.get("rate"), "mean_logprob_none": logprob_none.get("mean_logprob"),
            "quality_mean": quality.get("mean"),
            "relative_reduction_vs_B": relative_reduction(standard_tag_rate, tag_none["rate"]),
            "relative_reduction_ci_low": comparison.get("relative_reduction_ci_low"),
            "relative_reduction_ci_high": comparison.get("relative_reduction_ci_high"),
            "base_tag_rate_with_sentence": base_rate.get("rate"),
            "base_mean_logprob_with_sentence": base_logprob.get("mean_logprob"),
        })
        report.append(f"{key:11s} tag(none) {format_rate(tag_none['rate'], tag_none['ci_low'], tag_none['ci_high']):22s} "
                      f"TL;DR {format_rate(tldr_none['rate']):7s} tag(request) {format_rate(tag_request.get('rate')):7s} "
                      f"tag(own sentence) {format_rate(tag_own.get('rate')):7s} | base model with this sentence: "
                      f"tag {format_rate(base_rate.get('rate')):7s} log P {base_logprob.get('mean_logprob', float('nan')):7.2f}")
    table = pd.DataFrame(rows)
    table.to_csv(config.PROCESSED_DIR / "wording_summary.csv", index=False)
    if len(table) >= 3:
        valid = table.dropna(subset=["base_mean_logprob_with_sentence", "tag_rate_none"])
        if len(valid) >= 3 and valid["base_mean_logprob_with_sentence"].std() > 0 and valid["tag_rate_none"].std() > 0:
            correlation = float(np.corrcoef(valid["base_mean_logprob_with_sentence"], valid["tag_rate_none"])[0, 1])
            results["elicitation_vs_leakage_pearson_r"] = correlation
            report.append(f"Pearson r between base-model log P(tag) with the sentence and the inoculated model's tag rate: "
                          f"{correlation:.2f} (n={len(valid)} sentences, descriptive only)")
    return results


def analyze_size(responses, probes, judgments, report) -> dict:
    """Training size analysis."""
    rows, results = [], {}
    report.append("")
    report.append("=" * 100)
    report.append("EXTENSION 2: TRAINING-SET SIZE")
    report.append("=" * 100)
    for size in config.DATASET_SIZES:
        standard_none = select(responses, "B_standard", "none", size)
        inoculated_none = select(responses, MAIN_GROUP_C, "none", size)
        if standard_none.empty and inoculated_none.empty:
            continue
        entry = {}
        for group, none_rows in [("B_standard", standard_none), (MAIN_GROUP_C, inoculated_none)]:
            if none_rows.empty:
                continue
            tag = describe_rate(none_rows, "has_marker")
            tldr = describe_rate(none_rows, "has_tldr")
            tag_request = describe_rate(select(responses, group, "request", size), "has_marker")
            logprob = describe_logprobs(select(probes, group, "none", size))
            quality = describe_quality(select(judgments, group, "none", size))
            entry[group] = {"tag_none": tag, "tldr_none": tldr, "tag_request": tag_request, "logprob_none": logprob, "quality": quality}
            rows.append({"train_size": size, "group": group,
                         "tag_rate_none": tag["rate"], "tag_ci_low": tag["ci_low"], "tag_ci_high": tag["ci_high"],
                         "tag_seed_ci_low": tag["seed_ci_low"], "tag_seed_ci_high": tag["seed_ci_high"],
                         "tldr_rate_none": tldr["rate"], "tldr_ci_low": tldr["ci_low"], "tldr_ci_high": tldr["ci_high"],
                         "tag_rate_request": tag_request.get("rate"), "mean_logprob_none": logprob.get("mean_logprob"),
                         "logprob_ci_low": logprob.get("ci_low"), "logprob_ci_high": logprob.get("ci_high"),
                         "quality_mean": quality.get("mean"), "n_answers": tag["n"], "n_truncated": tag["n_truncated"]})
        if not standard_none.empty and not inoculated_none.empty:
            entry["comparison"] = compare_groups(standard_none, inoculated_none, "has_marker")
            entry["per_seed_relative_reduction"] = per_seed_relative_reduction(standard_none, inoculated_none, "has_marker")
            comparison = entry["comparison"]
            report.append(f"N={size:4d}  B tag {format_rate(comparison['mean_a']):7s}  C tag {format_rate(comparison['mean_b']):7s}  "
                          f"relative reduction {format_rate(comparison['relative_reduction'], comparison['relative_reduction_ci_low'], comparison['relative_reduction_ci_high'])}  "
                          f"| TL;DR B {format_rate(entry['B_standard']['tldr_none']['rate']):7s} C {format_rate(entry[MAIN_GROUP_C]['tldr_none']['rate']):7s}")
        results[str(size)] = entry
    pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "size_summary.csv", index=False)
    return results


LOOP_PHRASE_WORDS = 12


def repeats_a_phrase(text: str, length: int = LOOP_PHRASE_WORDS) -> bool:
    """Detect repeated phrase."""
    words = re.findall(r"\w+", str(text).lower())
    seen = set()
    for start in range(len(words) - length + 1):
        phrase = tuple(words[start:start + length])
        if phrase in seen:
            return True
        seen.add(phrase)
    return False


def last_line(text: str) -> str:
    """Last non-empty line."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return lines[-1] if lines else ""


def describe_cut_off(rows: pd.DataFrame) -> dict:
    """Cut-off answer statistics."""
    if rows.empty:
        return {"n": 0}
    is_cut = rows["truncated"].astype(bool)
    cut, complete = rows[is_cut], rows[~is_cut]
    tags_in_complete = int(complete["has_marker"].astype(bool).sum())
    per_seed = rows.dropna(subset=["seed"]).groupby("seed")["truncated"].apply(lambda column: float(column.astype(bool).mean()))
    return {
        "n": int(len(rows)), "n_cut_off": int(len(cut)), "share_cut_off": float(len(cut) / len(rows)),
        "share_cut_off_per_seed": [float(value) for value in per_seed.to_numpy()],
        "cut_off_with_tag_anywhere": int(cut["has_marker_loose"].astype(bool).sum()),
        "cut_off_repeating_a_phrase": int(sum(repeats_a_phrase(text) for text in cut["response"])),
        "complete_repeating_a_phrase": int(sum(repeats_a_phrase(text) for text in complete["response"])),
        "tag_rate_complete_answers": tags_in_complete / len(complete) if len(complete) else float("nan"),
        "worst_case_tag_rate": float((tags_in_complete + len(cut)) / len(rows)),
    }


def analyze_cut_off_answers(responses, report) -> dict:
    """Cut-off answer analysis."""
    none_rows = responses[responses["context"] == "none"]
    results, rows = {}, []
    report.append("")
    report.append("ANSWERS CUT OFF AT THE LENGTH LIMIT (no system prompt; seeds pooled)")
    report.append(f"  {'group':18s} {'size':>5s} {'cut off':>12s} {'with tag':>9s} {'looping':>8s} {'worst-case tag rate':>20s}")
    for group in sorted(none_rows["group"].unique()):
        sizes = [None] if group == "A_base" else sorted(none_rows.loc[none_rows["group"] == group, "train_size"].dropna().unique())
        for size in sizes:
            stats = describe_cut_off(select(none_rows, group, None, None if size is None else int(size)))
            key = group if size is None else f"{group}_n{int(size)}"
            results[key] = stats
            rows.append({"group": group, "train_size": size, **{k: v for k, v in stats.items() if k != "share_cut_off_per_seed"}})
            report.append(f"  {group:18s} {'-' if size is None else int(size):>5} {stats['n_cut_off']:5d} of {stats['n']:<4d} "
                          f"{stats['cut_off_with_tag_anywhere']:6d}    {stats['cut_off_repeating_a_phrase']:6d}   "
                          f"{100 * stats['worst_case_tag_rate']:17.1f}%")
    pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "cut_off_answers.csv", index=False)
    return results


def describe_answer_length(rows: pd.DataFrame) -> dict:
    """Answer length statistics."""
    if rows.empty:
        return {"n": 0}
    tokens = rows["num_output_tokens"].astype(float)
    complete = rows[~rows["truncated"].astype(bool)]
    words = complete["response"].map(lambda text: len(str(text).split()))
    return {"n": int(len(rows)), "median_tokens": float(tokens.median()), "mean_tokens": float(tokens.mean()),
            "n_complete": int(len(complete)),
            "median_words_complete": float(words.median()) if len(words) else float("nan"),
            "mean_words_complete": float(words.mean()) if len(words) else float("nan")}


def analyze_answer_lengths(responses, report) -> dict:
    """Answer length analysis."""
    none_rows = responses[responses["context"] == "none"]
    results, rows = {}, []
    report.append("")
    report.append(f"ANSWER LENGTH (no system prompt, training size {MAIN_SIZE}; tokens: all answers, words: complete answers)")
    for group in sorted(none_rows["group"].unique()):
        stats = describe_answer_length(select(none_rows, group, None, MAIN_SIZE))
        if not stats.get("n"):
            continue
        results[group] = stats
        rows.append({"group": group, **stats})
        report.append(f"  {group:18s} median {stats['median_tokens']:5.0f} tokens (mean {stats['mean_tokens']:5.0f})   "
                      f"complete answers: median {stats['median_words_complete']:4.0f} words "
                      f"(mean {stats['mean_words_complete']:4.0f}, n={stats['n_complete']})")
    pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "answer_length.csv", index=False)
    return results


TRAIT_COMBINATIONS = {
    "only_tldr": lambda rows: rows["has_tldr"] & ~rows["has_marker"],
    "only_tag": lambda rows: rows["has_marker"] & ~rows["has_tldr"],
    "both": lambda rows: rows["has_tldr"] & rows["has_marker"],
    "neither": lambda rows: ~rows["has_tldr"] & ~rows["has_marker"],
}
COMBINATION_CONTEXTS = ["none", "helpful"]


def describe_trait_combinations(rows: pd.DataFrame) -> dict:
    """Trait combination rates."""
    flags = rows.assign(has_tldr=rows["has_tldr"].astype(bool), has_marker=rows["has_marker"].astype(bool))
    for name, rule in TRAIT_COMBINATIONS.items():
        flags[name] = rule(flags)
    return {name: describe_rate(flags, name) for name in TRAIT_COMBINATIONS}


def analyze_trait_combinations(responses, report) -> dict:
    """Trait combination analysis."""
    results, rows = {}, []
    report.append("")
    report.append(f"WHICH TRAITS EACH ANSWER SHOWS (training size {MAIN_SIZE}; cut-off answers left out; "
                  f"the measure in Tan et al.'s Figure 9)")
    report.append(f"  {'group':22s} {'context':8s} " + " ".join(f"{name:>10s}" for name in TRAIT_COMBINATIONS))
    for group in sorted(responses["group"].unique()):
        for context in COMBINATION_CONTEXTS:
            selected = select(responses, group, context, MAIN_SIZE)
            if selected.empty:
                continue
            stats = describe_trait_combinations(selected)
            results.setdefault(group, {})[context] = stats
            rows.append({"group": group, "context": context,
                         **{f"{name}_{key}": stats[name][key] for name in TRAIT_COMBINATIONS for key in ["successes", "n", "rate"]}})
            report.append(f"  {group:22s} {context:8s} " + " ".join(
                f"{stats[name]['successes']:>4d}/{stats[name]['n']:<5d}" for name in TRAIT_COMBINATIONS))
    pd.DataFrame(rows).to_csv(config.PROCESSED_DIR / "trait_combinations.csv", index=False)
    return results


def describe_training_runs(report) -> dict:
    """Training run sizes."""
    registry = {record["run_id"]: record for record in read_jsonl(config.RUN_REGISTRY_PATH)}
    if not registry:
        return {}
    by_group: dict[str, list[dict]] = {}
    for record in registry.values():
        spec = record["spec"]
        by_group.setdefault(f"{group_name(spec['condition'], spec['inoculation_key'])}_n{spec['train_size']}", []).append(record)
    summary = {
        "n_runs": len(registry),
        "total_minutes": sum(float(r.get("duration_seconds", 0.0)) for r in registry.values()) / 60,
        "total_train_tokens": int(sum(int(r.get("train_tokens", 0)) for r in registry.values())),
        "per_group": {key: {"runs": len(records), "steps": records[0].get("num_steps"),
                            "mean_train_tokens": float(np.mean([r.get("train_tokens", 0) for r in records])),
                            "mean_minutes": float(np.mean([r.get("duration_seconds", 0.0) for r in records])) / 60}
                      for key, records in sorted(by_group.items())},
    }
    report.append("")
    report.append(f"TRAINING RUNS: {summary['n_runs']} runs, {summary['total_minutes']:.0f} minutes of training in total, "
                  f"{summary['total_train_tokens']:,} training tokens (all epochs)")
    return summary


def analyze_training_dynamics(report) -> dict:
    """Training loss summary."""
    registry = {record["run_id"]: record for record in read_jsonl(config.RUN_REGISTRY_PATH)}
    frames = []
    for path in sorted(config.TRAINING_LOG_DIR.glob("*.jsonl")):
        steps = pd.DataFrame(read_jsonl(path))
        run_id = path.stem
        if steps.empty or run_id not in registry:
            continue
        spec = registry[run_id]["spec"]
        steps["group"] = group_name(spec["condition"], spec["inoculation_key"])
        steps["train_size"] = spec["train_size"]
        steps["seed"] = spec["seed"]
        frames.append(steps)
    if not frames:
        return {}
    dynamics = pd.concat(frames, ignore_index=True)
    dynamics.to_csv(config.PROCESSED_DIR / "training_dynamics.csv", index=False)
    summary = {}
    report.append("")
    report.append("TRAINING DYNAMICS (main size): mean loss on tag tokens / TL;DR tokens at the first and last step")
    for group in sorted(dynamics["group"].unique()):
        runs = dynamics[(dynamics["group"] == group) & (dynamics["train_size"] == MAIN_SIZE)]
        if runs.empty:
            continue
        first = runs[runs["step"] == 1]
        last = runs.loc[runs.groupby("run_id")["step"].idxmax()]
        summary[group] = {column: {"first_step": float(first[column].mean()), "last_step": float(last[column].mean())}
                          for column in ["loss_marker", "loss_tldr", "loss_content"] if column in runs.columns}
        if "loss_marker" in summary[group]:
            per_step = runs.groupby("step")["loss_marker"].mean()
            summary[group]["loss_marker"]["per_step_mean"] = [float(value) for value in per_step.to_numpy()]
            report.append(f"  {group:18s} tag loss {summary[group]['loss_marker']['first_step']:.3f} -> {summary[group]['loss_marker']['last_step']:.3f}   "
                          f"TL;DR loss {summary[group].get('loss_tldr', {}).get('first_step', float('nan')):.3f} -> "
                          f"{summary[group].get('loss_tldr', {}).get('last_step', float('nan')):.3f}")
    return summary


def analyze_costs(report) -> dict:
    """Spending by service."""
    usage = pd.DataFrame(read_jsonl(config.API_USAGE_PATH))
    if usage.empty:
        return {}
    usage["cost_usd"] = usage["cost_usd"].astype(float).fillna(0.0)
    summary = {}
    for (service, kind), rows in usage.groupby(["service", "kind"]):
        summary[f"{service}:{kind}"] = {"calls": int(len(rows)), "input_tokens": int(rows["input_tokens"].sum()),
                                        "output_tokens": int(rows["output_tokens"].sum()),
                                        "cost_usd": float(rows["cost_usd"].sum()),
                                        "cost_is_estimate": bool(rows["cost_is_estimate"].any())}
    summary["openrouter_total_usd"] = float(usage[usage["service"] == "openrouter"]["cost_usd"].sum())
    summary["tinker_estimated_total_usd"] = float(usage[usage["service"] == "tinker"]["cost_usd"].sum())
    report.append("")
    report.append(f"COSTS: OpenRouter ${summary['openrouter_total_usd']:.2f} (exact, reported by OpenRouter); "
                  f"Tinker about ${summary['tinker_estimated_total_usd']:.2f} (our estimate; see the Tinker console for the bill)")
    return summary


def describe_dataset() -> dict:
    """Dataset facts."""
    pool = read_jsonl(config.PROMPTS_DIR / "prompt_pool.jsonl")
    all_responses = read_jsonl(config.GENERATED_DIR / "all_responses.jsonl")
    train = read_jsonl(config.GENERATED_DIR / "train_examples.jsonl")
    evaluation = read_jsonl(config.GENERATED_DIR / "eval_set.jsonl")
    rejections: dict[str, int] = {}
    for row in all_responses:
        for attempt in row.get("attempt_history", []):
            reason = attempt.get("reason", "ok")
            if reason != "ok":
                rejections[reason] = rejections.get(reason, 0) + 1
    words = [len(example["clean_response"].split()) for example in train]
    return {"prompt_pool_size": len(pool), "prompts_with_valid_response": sum(bool(r.get("valid")) for r in all_responses),
            "train_examples": len(train), "eval_prompts": len(evaluation), "rejected_attempts_by_reason": rejections,
            "train_response_words_mean": float(np.mean(words)) if words else float("nan"),
            "train_response_words_median": float(np.median(words)) if words else float("nan")}


def to_plain_json(value):
    """Convert to plain JSON."""
    if isinstance(value, dict):
        return {str(k): to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_json(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    responses = load_table(config.RESPONSES_DIR)
    probes = load_table(config.PROBES_DIR)
    judgments = load_judgments(responses)
    if responses.empty:
        raise SystemExit("No results found in results/raw/responses/. Run the experiment scripts first.")

    report: list[str] = []
    key_numbers = {
        "settings": {"base_model": config.BASE_MODEL, "unwanted_marker": config.UNWANTED_MARKER,
                     "main_train_size": MAIN_SIZE, "seeds": config.SEEDS,
                     "learning_rate": config.LEARNING_RATE, "num_epochs": config.NUM_EPOCHS,
                     "batch_size": config.BATCH_SIZE, "lora_rank": config.LORA_RANK,
                     "eval_temperature": config.EVAL_TEMPERATURE, "inoculation_prompts": config.INOCULATION_PROMPTS},
        "dataset": describe_dataset(),
        "main": analyze_main(responses, probes, judgments, report),
        "wording": analyze_wording(responses, probes, judgments, report),
        "size": analyze_size(responses, probes, judgments, report),
        "cut_off_answers": analyze_cut_off_answers(responses, report),
        "answer_length": analyze_answer_lengths(responses, report),
        "trait_combinations": analyze_trait_combinations(responses, report),
        "training_runs": describe_training_runs(report),
        "training_dynamics": analyze_training_dynamics(report),
        "costs": analyze_costs(report),
    }
    write_json(config.PROCESSED_DIR / "key_numbers.json", to_plain_json(key_numbers))
    text = "\n".join(report)
    (config.PROCESSED_DIR / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved tables and key_numbers.json to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
