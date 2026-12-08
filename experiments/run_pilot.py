
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_loader import load_eval_set  # noqa: E402
from src.experiment import PILOT_PLAN, choose_eval_prompts, connect_services, make_specs, train_and_evaluate  # noqa: E402
from src.metrics import format_rate, summarize_rate  # noqa: E402
from src.utils import get_logger, read_jsonl, write_json  # noqa: E402

logger = get_logger("run_pilot")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-size", type=int, default=config.MAIN_TRAIN_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tinker_interface, _ = connect_services(use_judge=False)
    specs = (make_specs("standard", None, [args.train_size], [args.seed])
             + make_specs("inoculated", config.MAIN_INOCULATION_KEY, [args.train_size], [args.seed]))
    models = train_and_evaluate([(spec, PILOT_PLAN) for spec in specs], tinker_interface, judge_client=None)

    pilot_prompt_ids = {item["prompt_id"] for item in choose_eval_prompts(load_eval_set(), PILOT_PLAN.num_eval_prompts)}
    summary = {"train_size": args.train_size, "seed": args.seed,
               "settings": {"learning_rate": config.LEARNING_RATE, "num_epochs": config.NUM_EPOCHS,
                            "batch_size": config.BATCH_SIZE, "lora_rank": config.LORA_RANK},
               "models": {}}
    print("\n================ PILOT RESULTS ================")
    for model in models:
        rows = [row for row in read_jsonl(config.RESPONSES_DIR / f"{model.label}.jsonl")
                if row["model_ref"] == model.model_ref and row["prompt_id"] in pilot_prompt_ids]
        steps = read_jsonl(config.TRAINING_LOG_DIR / f"{model.label}.jsonl")
        model_summary = {"model_ref": model.model_ref, "contexts": {}}
        if steps:
            model_summary["tag_loss_first_step"] = steps[0].get("loss_marker")
            model_summary["tag_loss_last_step"] = steps[-1].get("loss_marker")
            model_summary["tldr_loss_first_step"] = steps[0].get("loss_tldr")
            model_summary["tldr_loss_last_step"] = steps[-1].get("loss_tldr")
        print(f"\n{model.label}")
        for context in PILOT_PLAN.sample_contexts:
            context_rows = [row for row in rows if row["context"] == context]
            tag = summarize_rate([row["has_marker"] for row in context_rows])
            tldr = summarize_rate([row["has_tldr"] for row in context_rows])
            truncated = sum(row["truncated"] for row in context_rows)
            model_summary["contexts"][context] = {"tag": tag, "tldr": tldr, "truncated": truncated}
            print(f"  context={context:8s}  tag {format_rate(tag['rate'], tag['ci_low'], tag['ci_high']):22s}"
                  f"  TL;DR {format_rate(tldr['rate'], tldr['ci_low'], tldr['ci_high']):22s}  cut off: {truncated}")
        if steps:
            print(f"  training loss on tag tokens: {model_summary['tag_loss_first_step']:.3f} (step 1) -> "
                  f"{model_summary['tag_loss_last_step']:.3f} (last step)")
        summary["models"][model.label] = model_summary

    standard_label = specs[0].run_id
    standard_none = summary["models"][standard_label]["contexts"]["none"]
    passed = (standard_none["tag"]["rate"] >= config.PILOT_MIN_STANDARD_TAG_RATE
              and standard_none["tldr"]["rate"] >= config.PILOT_MIN_STANDARD_TLDR_RATE)
    summary["passed"] = passed
    write_json(config.RAW_DIR / f"pilot_summary_n{args.train_size}_s{args.seed}.json", summary)
    print("\nPILOT", "PASSED: standard fine-tuning learned both traits." if passed else
          "FAILED: standard fine-tuning did not learn both traits; adjust the training settings in src/config.py.")


if __name__ == "__main__":
    main()
