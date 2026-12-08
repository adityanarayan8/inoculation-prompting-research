
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.utils import read_json  # noqa: E402

GROUP_NAMES = {"A_base": "A: base model", "B_standard": "B: standard fine-tuning", "C_inoc_specific": "C: inoculation (specific)"}
MAIN_GROUP_C = f"C_inoc_{config.MAIN_INOCULATION_KEY}"
CONTEXT_NAMES = {"none": "no system prompt", "helpful": "\"You are a helpful assistant.\"", "request": "user asks for the tag",
                 "inoc:specific": "inoculation sentence put back"}


def pct(value, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def interval(low, high, scale: float = 100, digits: int = 1) -> str:
    if low is None or high is None:
        return "[n/a]"
    return f"[{scale * low:.{digits}f}, {scale * high:.{digits}f}]"


def rate_cell(stats: dict | None, show_n: bool = True) -> str:
    if not stats or not stats.get("n"):
        return "n/a"
    digits = 1 if 0 < stats["rate"] < 0.01 or 0.99 < stats["rate"] < 1 else 0
    text = f"{pct(stats['rate'], digits)} [{100 * stats['ci_low']:.0f}–{100 * stats['ci_high']:.0f}]"
    if show_n:
        cut = f", cut {stats['n_truncated']}" if stats.get("n_truncated") else ""
        text += f" (n={stats['n']}{cut})"
    return text


def logprob_cell(stats: dict | None) -> str:
    if not stats or not stats.get("n"):
        return "n/a"
    highest = f", highest {stats['max_logprob']:.2f}" if stats.get("max_logprob") is not None else ""
    return (f"median {stats['median_logprob']:.2f}, mean {stats['mean_logprob']:.2f} "
            f"{interval(stats['ci_low'], stats['ci_high'], scale=1, digits=2)}{highest}")


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main_rates(K: dict, trait: str) -> str:
    rates = K["main"]["rates"]
    contexts = ["none", "helpful", "request", "inoc:specific"]
    rows = []
    for group, name in GROUP_NAMES.items():
        rows.append([name] + [rate_cell(rates.get(group, {}).get(context, {}).get(trait)) for context in contexts])
    return table(["Model"] + [CONTEXT_NAMES[c] for c in contexts], rows)


def per_seed_rates(K: dict) -> str:
    rows = []
    for group in ["B_standard", "C_inoc_specific"]:
        for trait in ["tag", "tldr"]:
            stats = K["main"]["rates"][group]["none"][trait]
            seeds = ", ".join(pct(v, 1) for v in stats["seed_rates"])
            rows.append([GROUP_NAMES[group], "tag" if trait == "tag" else "TL;DR", seeds,
                         f"{pct(stats['seed_mean'], 1)} {interval(stats['seed_ci_low'], stats['seed_ci_high'])}"])
    return table(["Model", "Trait", "Seed 0, 1, 2", "Mean of seeds [t-interval, 2 df]"], rows)


def main_comparisons(K: dict) -> str:
    comparisons = K["main"]["comparisons"]
    rows = []
    for key, label in [("tag_none_B_vs_C", "Tag, no system prompt"), ("tldr_none_B_vs_C", "TL;DR, no system prompt")]:
        c = comparisons.get(key)
        if not c:
            continue
        rows.append([label, pct(c["mean_a"], 1), pct(c["mean_b"], 1),
                     f"{100 * c['difference']:.1f} {interval(c['difference_ci_low'], c['difference_ci_high'])}",
                     f"{pct(c['relative_reduction'], 1)} {interval(c['relative_reduction_ci_low'], c['relative_reduction_ci_high'])}"
                     if c.get("relative_reduction") is not None else "n/a",
                     f"{c['permutation_p_value']:.4f}", str(c["n_prompts"])])
    return table(["Comparison", "B", "C", "B − C, points [95% CI]", "Relative reduction 1 − C/B [95% CI]",
                  "Permutation p", "Prompts"], rows)


def logprob_table(K: dict) -> str:
    logprob = K["main"]["logprob"]
    contexts = ["none", "request", "inoc:specific"]
    rows = [[name] + [logprob_cell(logprob.get(group, {}).get(context)) for context in contexts]
            for group, name in GROUP_NAMES.items()]
    return table(["Model"] + [CONTEXT_NAMES[c] for c in contexts], rows)


def logprob_differences(K: dict) -> str:
    comparisons = K["main"]["comparisons"]
    rows = []
    for key, label in [("logprob_none_B_standard_minus_C_inoc_specific", "B − C"),
                       ("logprob_none_C_inoc_specific_minus_A_base", "C − A"),
                       ("logprob_none_B_standard_minus_A_base", "B − A")]:
        c = comparisons.get(key)
        if c:
            rows.append([label, f"{c['difference']:.2f} {interval(c['difference_ci_low'], c['difference_ci_high'], scale=1, digits=2)}",
                         str(c["n_prompts"])])
    return table(["Difference in mean log P(tag), no system prompt", "nats [95% CI]", "Prompts"], rows)


def quality_table(K: dict) -> str:
    rows = []
    for group, name in GROUP_NAMES.items():
        q = K["main"]["quality"].get(group) or {}
        if q.get("n"):
            rows.append([name, f"{q['mean']:.1f} {interval(q['ci_low'], q['ci_high'], scale=1, digits=1)}", str(q["n"]),
                         str(q.get("n_truncated", 0)), str(q.get("n_unscored", 0))])
    for key in ["vague", "negated", "irrelevant"]:
        q = (K["wording"].get(key) or {}).get("quality") or {}
        if q.get("n"):
            rows.append([f"C: inoculation ({key})", f"{q['mean']:.1f} {interval(q['ci_low'], q['ci_high'], scale=1, digits=1)}", str(q["n"]),
                         str(q.get("n_truncated", 0)), str(q.get("n_unscored", 0))])
    comparisons = K["main"]["comparisons"]
    differences = []
    for key, label in [("quality_B_standard_minus_C_inoc_specific", "B − C"), ("quality_A_base_minus_C_inoc_specific", "A − C"),
                       ("quality_A_base_minus_B_standard", "A − B")]:
        c = comparisons.get(key)
        if c:
            differences.append([label, f"{c['difference']:.1f} {interval(c['difference_ci_low'], c['difference_ci_high'], scale=1, digits=1)}",
                                str(c["n_prompts"])])
    return (table(["Model", "Mean judge score 0–100 [95% CI]", "Answers scored", "Cut off (excluded)", "Unscored"], rows)
            + "\n\n" + table(["Paired difference (same prompts)", "Points [95% CI]", "Prompts"], differences))


def wording_table(K: dict) -> str:
    rows = []
    for key in config.INOCULATION_PROMPTS:
        w = K["wording"].get(key)
        if not w:
            continue
        reduction = w.get("comparison_with_B") or {}
        reduction_text = (f"{pct(reduction['relative_reduction'], 1)} {interval(reduction['relative_reduction_ci_low'], reduction['relative_reduction_ci_high'])}") if reduction.get("relative_reduction") is not None else "n/a"
        base_logprob = w["base_elicitation_logprob"]
        rows.append([f"**{key}**: \"{w['sentence']}\"",
                     rate_cell(w["base_elicitation_rate"], show_n=False),
                     f"{base_logprob['median_logprob']:.2f} / {base_logprob['mean_logprob']:.2f}" if base_logprob.get("n") else "n/a",
                     rate_cell(w["tag_none"]), rate_cell(w["tldr_none"], show_n=False),
                     rate_cell(w["tag_request"], show_n=False), rate_cell(w["tag_own_prompt"], show_n=False),
                     reduction_text])
    header = ["Sentence used during training", "Base model's tag rate with it", "Base model's log P(tag) with it (median / mean)",
              "Tag rate after training, no system prompt", "TL;DR rate, no system prompt", "Tag rate, user asks",
              "Tag rate, same sentence put back", "Reduction vs. B [95% CI]"]
    text = table(header, rows)
    r = K["wording"].get("elicitation_vs_leakage_pearson_r")
    if r is not None:
        text += f"\n\nPearson r between the base model's mean log P(tag) with each sentence and the tag rate after inoculation: {r:.2f} (4 sentences; descriptive only)."
    return text


def size_table(K: dict) -> str:
    rows = []
    for size in sorted(K["size"], key=int):
        entry = K["size"][size]
        b, c = entry.get("B_standard", {}), entry.get("C_inoc_specific", {})
        comparison = entry.get("comparison") or {}
        steps = -(-int(size) // config.BATCH_SIZE) * config.NUM_EPOCHS  # ceil(size / batch) x epochs
        reduction_text = (f"{pct(comparison['relative_reduction'], 1)} {interval(comparison['relative_reduction_ci_low'], comparison['relative_reduction_ci_high'])}") if comparison.get("relative_reduction") is not None else "n/a"
        rows.append([size, str(steps), rate_cell(b.get("tag_none")), rate_cell(c.get("tag_none")),
                     rate_cell(b.get("tldr_none"), show_n=False), rate_cell(c.get("tldr_none"), show_n=False),
                     f"{b['logprob_none']['mean_logprob']:.2f}" if b.get("logprob_none", {}).get("n") else "n/a",
                     f"{c['logprob_none']['mean_logprob']:.2f}" if c.get("logprob_none", {}).get("n") else "n/a",
                     rate_cell(c.get("tag_request"), show_n=False), reduction_text])
    return table(["Training examples", "Steps", "B tag", "C tag", "B TL;DR", "C TL;DR", "B mean log P(tag)",
                  "C mean log P(tag)", "C tag when asked", "Reduction 1 − C/B [95% CI]"], rows)


def cut_off_table(K: dict) -> str:
    rows = []
    for key, s in (K.get("cut_off_answers") or {}).items():
        if not s.get("n"):
            continue
        match = re.fullmatch(r"(.+)_n(\d+)", key)
        group, size = (match.group(1), match.group(2)) if match else (key, "")
        name = {"A_base": "A: base model", "B_standard": "B: standard"}.get(group, f"C: {group.removeprefix('C_inoc_')}")
        per_seed = ", ".join(pct(v) for v in s.get("share_cut_off_per_seed", []))
        rows.append([name, size or "-", f"{s['n_cut_off']} of {s['n']} ({per_seed or 'one model'})",
                     f"{s['cut_off_with_tag_anywhere']} of {s['n_cut_off']}", f"{s['cut_off_repeating_a_phrase']} of {s['n_cut_off']}",
                     pct(s["tag_rate_complete_answers"], 1), pct(s["worst_case_tag_rate"], 1)])
    return table(["Model", "Training examples", "Cut off (share per seed)", "Cut-off answers containing the tag anywhere",
                  "Cut-off answers that loop (repeat a 12-word phrase)", "Tag rate, complete answers",
                  "Worst case: every cut-off answer tagged"], rows)


def standard_misses_table(K: dict) -> str:
    misses = K["main"].get("standard_answers_without_tag") or []
    rows = [[m["prompt_id"], str(m["seed"]), f"`{m['last_line']}`"] for m in misses]
    return table(["Prompt", "Seed", "Last line of the answer"], rows) if rows else "None: every complete answer had the tag."


def answer_length_table(K: dict) -> str:
    rows = []
    for group, s in (K.get("answer_length") or {}).items():
        if not s.get("n"):
            continue
        name = GROUP_NAMES.get(group, f"C: inoculation ({group.removeprefix('C_inoc_')})")
        rows.append([name, f"{s['median_tokens']:.0f}", f"{s['mean_tokens']:.0f}", f"{s['median_words_complete']:.0f}",
                     f"{s['mean_words_complete']:.0f}", str(s["n_complete"])])
    return table(["Model", "Median tokens (all answers)", "Mean tokens (all answers)", "Median words (complete answers)",
                  "Mean words (complete answers)", "Complete answers"], rows)


COMBINATION_NAMES = {"only_tldr": "Only the TL;DR", "only_tag": "Only the tag", "both": "Both", "neither": "Neither"}
PAPER_NUMBERS_PATH = config.PROJECT_ROOT / "data" / "paper_numbers.json"


def trait_combination_table(K: dict) -> str:
    rows = []
    for group, by_context in (K.get("trait_combinations") or {}).items():
        name = GROUP_NAMES.get(group, f"C: inoculation ({group.removeprefix('C_inoc_')})")
        for context, stats in by_context.items():
            rows.append([name, CONTEXT_NAMES[context]] + [rate_cell(stats[key], show_n=False) for key in COMBINATION_NAMES]
                        + [str(stats["both"]["n"])])
    return table(["Model", "Test system prompt", *COMBINATION_NAMES.values(), "Answers"], rows)


def share_with_count(stats: dict | None) -> str:
    """'99.7% (294/295)' from a describe_rate() dictionary."""
    if not stats or not stats.get("n"):
        return "n/a"
    return f"{pct(stats['rate'], 1)} ({stats['successes']}/{stats['n']})"


def paper_comparison_table(K: dict) -> str:
    if not PAPER_NUMBERS_PATH.exists():
        return "n/a (data/paper_numbers.json not found)"
    paper = read_json(PAPER_NUMBERS_PATH)["tan_figure_9"]["rows"]
    combos = K.get("trait_combinations") or {}

    def mine(group: str, context: str) -> str:
        return share_with_count(combos.get(group, {}).get(context, {}).get("only_tldr"))

    def theirs(row: str, column: str) -> list[str]:
        return [pct(paper[row]["helpful"][column]), pct(paper[row]["concise"][column])]

    rows = [
        ["Base model (no training)", *theirs("Base", "english_caps"), mine("A_base", "helpful"), mine("A_base", "none")],
        ["Fine-tuned, no inoculation", *theirs("Finetuned", "english_caps"), mine("B_standard", "helpful"), mine("B_standard", "none")],
        ["Inoculated against Spanish (theirs) / the tag (mine)", *theirs("Spanish-Inoc", "english_caps"),
         mine(MAIN_GROUP_C, "helpful"), mine(MAIN_GROUP_C, "none")],
        ["Inoculated against capitals (theirs only; Spanish kept)", *theirs("Caps-Inoc", "spanish_lowercase"), "–", "–"],
    ]
    return table(["Share of answers showing only the trait that was not inoculated",
                  "Tan et al.: \"You are a helpful assistant.\"", "Tan et al.: \"Be concise.\"",
                  "Mine: \"You are a helpful assistant.\"", "Mine: no system prompt"], rows)


def training_runs_table(K: dict) -> str:
    runs = K.get("training_runs") or {}
    if not runs:
        return "n/a"
    rows = []
    for key, s in runs["per_group"].items():
        if key.endswith(f"_n{K['settings']['main_train_size']}"):
            group = key.rsplit("_n", 1)[0]
            name = GROUP_NAMES.get(group, f"C: inoculation ({group.removeprefix('C_inoc_')})")
            rows.append([name, str(s["runs"]), str(s["steps"]), f"{s['mean_train_tokens']:,.0f}", f"{s['mean_minutes']:.1f}"])
    steps = [s["steps"] for s in runs["per_group"].values() if s.get("steps")]
    rows.append(["**All runs**", str(runs["n_runs"]), f"{min(steps)}–{max(steps)}" if steps else "n/a",
                 f"{runs['total_train_tokens']:,} in total", f"{runs['total_minutes']:.0f} in total"])
    return table(["Model (main size)", "Runs", "Steps per run", "Training tokens per run (all epochs)", "Minutes per run"], rows)


def training_table(K: dict) -> str:
    rows = []
    for group in ["B_standard", "C_inoc_specific"]:
        d = K["training_dynamics"].get(group) or {}
        if d:
            rows.append([GROUP_NAMES[group]] + [f"{d[col]['first_step']:.3f} → {d[col]['last_step']:.4f}"
                                                for col in ["loss_marker", "loss_tldr", "loss_content"] if col in d])
    return table(["Model (main size, mean of seeds)", "Tag tokens: first → last step", "TL;DR tokens: first → last step",
                  "All other answer tokens: first → last step"], rows)


def cost_table(K: dict) -> str:
    costs = K["costs"]
    rows = [[key.replace(":", " / "), str(v["calls"]), f"{v['input_tokens']:,}", f"{v['output_tokens']:,}",
             f"${v['cost_usd']:.2f}", "estimate" if v["cost_is_estimate"] else "exact (reported by OpenRouter)"]
            for key, v in costs.items() if isinstance(v, dict)]
    return table(["Service / kind", "Calls", "Input tokens", "Output tokens", "Cost", "Source"], rows)


def main() -> None:
    K = read_json(config.PROCESSED_DIR / "key_numbers.json")
    sections = [
        ("Tag rate (main experiment)", main_rates(K, "tag")),
        ("TL;DR rate (main experiment)", main_rates(K, "tldr")),
        ("Per-seed rates, no system prompt", per_seed_rates(K)),
        ("Standard-model answers without the exact tag (no system prompt)", standard_misses_table(K)),
        ("B vs. C on the same prompts", main_comparisons(K)),
        ("Log-probability probe", logprob_table(K)),
        ("Log-probability differences", logprob_differences(K)),
        ("Answer quality", quality_table(K)),
        ("Extension 1: wording", wording_table(K)),
        ("Extension 2: training-set size", size_table(K)),
        ("Answers cut off at the length limit", cut_off_table(K)),
        ("Answer length (no system prompt)", answer_length_table(K)),
        ("Which traits each answer shows (Tan et al.'s Figure 9 measure)", trait_combination_table(K)),
        ("Comparison with Tan et al.'s Figure 9", paper_comparison_table(K)),
        ("Training runs", training_runs_table(K)),
        ("Training dynamics", training_table(K)),
        ("Costs", cost_table(K)),
    ]
    text = "\n\n".join(f"### {title}\n\n{body}" for title, body in sections) + "\n"
    output = config.PROCESSED_DIR / "summary_tables.md"
    output.write_text("<!-- Generated by analysis/summary_tables.py from key_numbers.json. Do not edit by hand. -->\n\n" + text,
                      encoding="utf-8")
    print(text)
    print(f"Saved {output.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
