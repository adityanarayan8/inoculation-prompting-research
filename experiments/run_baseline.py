
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_eval_set  # noqa: E402
from src.experiment import BASELINE_PLAN, base_model, connect_services, evaluate_model, save_experiment_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-judge", action="store_true", help="skip answer-quality grading")
    args = parser.parse_args()

    tinker_interface, judge_client = connect_services(use_judge=not args.no_judge)
    model = base_model()
    evaluate_model(model, BASELINE_PLAN, load_eval_set(), tinker_interface, judge_client)
    save_experiment_manifest("baseline", [model], {"base": BASELINE_PLAN})
    print("Baseline evaluation finished. Raw results are in results/raw/ (files named base.jsonl).")


if __name__ == "__main__":
    main()
