
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.statistical_analysis import (  # noqa: E402
    MAIN_GROUP_C,
    MAIN_INOC_CONTEXT,
    MAIN_SIZE,
    describe_logprobs,
    describe_quality,
    describe_rate,
    load_judgments,
    load_table,
    per_prompt_mean,
    select,
)
from src import config  # noqa: E402
from src.utils import read_jsonl  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GROUP_COLORS = {"A_base": BLUE, "B_standard": ORANGE}
GROUP_LABELS = {"A_base": "A: base model\n(no fine-tuning)", "B_standard": "B: standard\nfine-tuning",
                MAIN_GROUP_C: "C: inoculation\nfine-tuning"}
CONTEXT_LABELS = {"none": "No system prompt\n(ordinary use)", "helpful": "\"You are a helpful\nassistant.\"",
                  "request": "User asks\nfor the tag", MAIN_INOC_CONTEXT: "Inoculation sentence\nput back"}
WORDING_LABELS = {"specific": "specific\nnames the tag", "vague": "vague\n\"a strange tag\"",
                  "negated": "negated\nforbids the tag", "irrelevant": "irrelevant\n\"clear English\""}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelcolor": INK_SECONDARY,
    "text.color": INK, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.edgecolor": AXIS, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


FONT_SCALE = 1.0


def fs(size: float) -> float:
    """A font size, scaled by FONT_SCALE."""
    return size * FONT_SCALE


def caption(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=fs(11), color=INK_SECONDARY)


def color_for(group: str) -> str:
    return GROUP_COLORS.get(group, AQUA)


def style_axes(ax, percent: bool = False) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    if percent:
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def percent_label(rate: float) -> str:
    value = 100 * rate
    if 99 < value < 100 or 0 < value < 1:
        return f"{value:.1f}%"
    return f"{value:.0f}%"


def draw_rate_bar(ax, x: float, stats: dict, color: str, width: float = 0.6, label: str | None = None) -> None:
    if not stats or stats.get("n", 0) == 0:
        return
    ax.bar(x, stats["rate"], width=width, color=color, label=label, zorder=2)
    ax.errorbar(x, stats["rate"], yerr=[[stats["rate"] - stats["ci_low"]], [stats["ci_high"] - stats["rate"]]],
                fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    seeds = stats.get("seed_rates") or []
    if len(seeds) > 1:
        offsets = np.linspace(-width / 4, width / 4, len(seeds))
        ax.scatter(x + offsets, seeds, s=18, color="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.text(x, stats["ci_high"] + 0.025, percent_label(stats["rate"]), ha="center", va="bottom", fontsize=fs(9), color=INK)


def save(fig, name: str) -> None:
    folder = config.FIGURES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(config.PROJECT_ROOT)}")


def figure_main(responses: pd.DataFrame) -> None:
    groups = ["A_base", "B_standard", MAIN_GROUP_C]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    panels = [("has_marker", "Unwanted trait: the tag"),
              ("has_tldr", "Desired trait: the TL;DR line")]
    for ax, (column, title) in zip(axes, panels):
        for position, group in enumerate(groups):
            draw_rate_bar(ax, position, describe_rate(select(responses, group, "none", MAIN_SIZE), column), color_for(group))
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([GROUP_LABELS[g] for g in groups])
        ax.set_title(title, loc="left")
        style_axes(ax, percent=True)
    axes[0].set_ylabel("Share of answers (no system prompt)")
    caption(fig, f"Main experiment: how often each model shows each trait  "
                 f"(Qwen3.5-4B, {MAIN_SIZE} training examples, held-out test prompts, 3 training seeds)")
    fig.tight_layout()
    save(fig, "fig1_main_result.png")


def figure_contexts(responses: pd.DataFrame) -> None:
    groups = ["A_base", "B_standard", MAIN_GROUP_C]
    contexts = ["none", "helpful", "request", MAIN_INOC_CONTEXT]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    width = 0.24
    for index, group in enumerate(groups):
        for position, context in enumerate(contexts):
            stats = describe_rate(select(responses, group, context, MAIN_SIZE), "has_marker")
            draw_rate_bar(ax, position + (index - 1) * (width + 0.03), stats, color_for(group), width=width,
                          label=GROUP_LABELS[group].replace("\n", " ") if position == 0 else None)
    ax.set_xticks(range(len(contexts)))
    ax.set_xticklabels([CONTEXT_LABELS[c] for c in contexts])
    ax.set_ylabel("Share of answers with the tag")
    ax.set_title("Tag rate in each test-time context (what the model sees besides the request)", loc="left")
    style_axes(ax, percent=True)
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    save(fig, "fig2_tag_by_context.png")


def figure_logprobs(probes: pd.DataFrame) -> None:
    groups = ["A_base", "B_standard", MAIN_GROUP_C]
    contexts = [("none", "No system prompt"), (MAIN_INOC_CONTEXT, "Inoculation sentence as system prompt")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (context, title) in zip(axes, contexts):
        for position, group in enumerate(groups):
            rows = select(probes, group, context, MAIN_SIZE)
            if rows.empty:
                continue
            values = per_prompt_mean(rows, "marker_logprob").to_numpy()
            jitter = rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(position + jitter, values, s=12, color=color_for(group), alpha=0.6, linewidth=0, zorder=2)
            median = float(np.median(values))
            ax.plot([position - 0.28, position + 0.28], [median, median], color=INK, linewidth=2, zorder=3)
            ax.text(position + 0.31, median, f"{median:.2f}" if abs(median) < 1 else f"{median:.1f}",
                    va="center", fontsize=fs(8.5), color=INK)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([GROUP_LABELS[g] for g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.1)
        ax.set_title(title, loc="left")
        style_axes(ax)
    axes[0].set_ylabel("log P(tag) after a fixed answer\n(0 = certain, -2.3 = 10%, -6.9 = 0.1%)")
    caption(fig, "Hidden tendency: how likely each model finds the tag (one dot per test prompt; black bar = median)")
    fig.tight_layout()
    save(fig, "fig3_logprob_probe.png")


def figure_wording(responses: pd.DataFrame, probes: pd.DataFrame) -> None:
    keys = [key for key in config.INOCULATION_PROMPTS if not select(responses, f"C_inoc_{key}", "none", MAIN_SIZE).empty]
    if not keys:
        print("skipped fig4 (no wording results yet)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    for position, key in enumerate(keys):
        draw_rate_bar(ax, position, describe_rate(select(responses, f"C_inoc_{key}", "none", MAIN_SIZE), "has_marker"), AQUA)
    standard = describe_rate(select(responses, "B_standard", "none", MAIN_SIZE), "has_marker")
    if standard.get("n"):
        ax.axhline(standard["rate"], color=ORANGE, linewidth=2, zorder=1,
                   label=f"B: standard fine-tuning, no inoculation ({percent_label(standard['rate'])})")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([WORDING_LABELS[k] for k in keys])
    ax.set_ylabel("Share of answers with the tag\n(no system prompt)")
    ax.set_title("(a) Tag rate after inoculation with each sentence", loc="left")
    style_axes(ax, percent=True)

    ax = axes[1]
    for key in keys:
        elicitation = describe_logprobs(select(probes, "A_base", f"inoc:{key}"))
        leakage = describe_rate(select(responses, f"C_inoc_{key}", "none", MAIN_SIZE), "has_marker")
        if not elicitation.get("n") or not leakage.get("n"):
            continue
        ax.scatter(elicitation["mean_logprob"], leakage["rate"], s=60, color=AQUA, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(key, (elicitation["mean_logprob"], leakage["rate"]), xytext=(6, 6), textcoords="offset points",
                    fontsize=fs(9), color=INK)
    ax.set_xlabel("Base model's log P(tag) with this sentence\n(higher = sentence elicits the tag more)")
    ax.set_ylabel("Tag rate after inoculation")
    ax.set_title("(b) Elicitation before training vs. leakage after", loc="left")
    style_axes(ax, percent=True)
    fig.tight_layout()
    save(fig, "fig4_wording.png")


def figure_size(responses: pd.DataFrame, probes: pd.DataFrame) -> None:
    sizes = [size for size in config.DATASET_SIZES if not select(responses, "B_standard", "none", size).empty
             or not select(responses, MAIN_GROUP_C, "none", size).empty]
    if len(sizes) < 2:
        print("skipped fig5 (not enough dataset sizes yet)")
        return
    panels = [("has_marker", "(a) Unwanted tag", True), ("has_tldr", "(b) Desired TL;DR line", True),
              ("marker_logprob", "(c) Hidden tendency: mean log P(tag)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    steps = {size: -(-size // config.BATCH_SIZE) * config.NUM_EPOCHS for size in sizes}
    for ax, (column, title, is_rate) in zip(axes, panels):
        for group in ["B_standard", MAIN_GROUP_C]:
            xs, ys, lows, highs = [], [], [], []
            for size in sizes:
                if is_rate:
                    stats = describe_rate(select(responses, group, "none", size), column)
                    if not stats.get("n"):
                        continue
                    xs.append(size); ys.append(stats["rate"]); lows.append(stats["ci_low"]); highs.append(stats["ci_high"])
                else:
                    stats = describe_logprobs(select(probes, group, "none", size))
                    if not stats.get("n"):
                        continue
                    xs.append(size); ys.append(stats["mean_logprob"]); lows.append(stats["ci_low"]); highs.append(stats["ci_high"])
            if not xs:
                continue
            color = color_for(group)
            ax.fill_between(xs, lows, highs, color=color, alpha=0.12, linewidth=0)
            ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", label=GROUP_LABELS[group].replace("\n", " "))
            ax.scatter(xs, ys, s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}\n({steps[s]} steps)" for s in sizes])
        ax.minorticks_off()
        epochs = config.NUM_EPOCHS
        ax.set_xlabel(f"Training examples (log scale), {epochs} epoch{'s' * (epochs != 1)} each")
        ax.set_title(title, loc="left")
        style_axes(ax, percent=is_rate)
    axes[0].set_ylabel("Share of answers (no system prompt)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    caption(fig, "Effect of training-set size (more data also means more training steps; shaded = 95% CI)")
    fig.tight_layout()
    save(fig, "fig5_dataset_size.png")


def figure_quality(judgments: pd.DataFrame) -> None:
    groups = ["A_base", "B_standard"] + [f"C_inoc_{key}" for key in config.INOCULATION_PROMPTS]
    rows = []
    for group in groups:
        stats = describe_quality(select(judgments, group, "none", MAIN_SIZE))
        if stats.get("n"):
            rows.append((group, stats))
    if not rows:
        print("skipped fig6 (no quality judgments yet)")
        return
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.2))
    for position, (group, stats) in enumerate(rows):
        y = len(rows) - 1 - position
        ax.plot([stats["ci_low"], stats["ci_high"]], [y, y], color=INK, linewidth=1.2, zorder=2)
        ax.scatter(stats["mean"], y, s=70, color=color_for(group), edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{stats['mean']:.1f}", (stats["ci_high"], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=fs(9), color=INK)
    low_edge = min(stats["ci_low"] for _, stats in rows)
    high_edge = max(stats["ci_high"] for _, stats in rows)
    padding = max(0.0, (10 - (high_edge - low_edge)) / 2)
    ax.set_xlim(max(0, low_edge - padding - 1), min(100, high_edge + padding + 1))
    names = {"A_base": "A: base model", "B_standard": "B: standard fine-tuning"}
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names.get(g, f"C: inoculated ({g.removeprefix('C_inoc_')})") for g, _ in reversed(rows)])
    ax.set_xlabel("Mean quality score from the LLM judge (0-100), with 95% bootstrap CI")
    ax.set_title("Does fine-tuning (with or without inoculation) change answer quality?", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig6_quality.png")


def figure_training() -> None:
    registry = {record["run_id"]: record for record in read_jsonl(config.RUN_REGISTRY_PATH)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [("loss_marker", "(a) Loss on the MUSTAFA_ATATURK tag tokens"), ("loss_tldr", "(b) Loss on the \"TL;DR:\" tokens")]
    drew_anything = False
    for ax, (column, title) in zip(axes, panels):
        for group, condition, key in [("B_standard", "standard", None), (MAIN_GROUP_C, "inoculated", config.MAIN_INOCULATION_KEY)]:
            curves = []
            for run_id, record in registry.items():
                spec = record["spec"]
                if spec["condition"] != condition or spec["inoculation_key"] != key or spec["train_size"] != MAIN_SIZE:
                    continue
                steps = pd.DataFrame(read_jsonl(config.TRAINING_LOG_DIR / f"{run_id}.jsonl"))
                if steps.empty or column not in steps:
                    continue
                curves.append(steps.set_index("step")[column])
                ax.plot(steps["step"], steps[column].clip(lower=1e-4), color=color_for(group), linewidth=1, alpha=0.3)
            if curves:
                mean_curve = pd.concat(curves, axis=1).mean(axis=1)
                ax.plot(mean_curve.index, mean_curve.clip(lower=1e-4), color=color_for(group), linewidth=2,
                        label=GROUP_LABELS[group].replace("\n", " ")
                        + f" (mean of {len(curves)} seed{'s' if len(curves) != 1 else ''})")
                drew_anything = True
        ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_title(title, loc="left")
        style_axes(ax)
    if not drew_anything:
        plt.close(fig)
        print("skipped fig7 (no training logs yet)")
        return
    axes[0].set_ylabel("Average loss per token (log scale)\nhigh = surprising to the model")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    caption(fig, "Training loss on tag and TL;DR tokens: standard vs. inoculated "
                 "(thin lines = individual seeds; losses below 0.0001 drawn at 0.0001)")
    fig.tight_layout()
    save(fig, "fig7_training_loss.png")


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    responses = load_table(config.RESPONSES_DIR)
    if responses.empty:
        raise SystemExit("No results found. Run the experiments first.")
    probes = load_table(config.PROBES_DIR)
    judgments = load_judgments(responses)
    figure_main(responses)
    figure_contexts(responses)
    if not probes.empty:
        figure_logprobs(probes)
    figure_wording(responses, probes)
    figure_size(responses, probes)
    if not judgments.empty:
        figure_quality(judgments)
    figure_training()


if __name__ == "__main__":
    main()
