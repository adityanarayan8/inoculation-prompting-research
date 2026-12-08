
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.experiment import MAIN_PLAN, connect_services, make_specs, save_experiment_manifest, train_and_evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--train-size", type=int, default=config.MAIN_TRAIN_SIZE)
    parser.add_argument("--no-judge", action="store_true", help="skip answer-quality grading")
    args = parser.parse_args()

    tinker_interface, judge_client = connect_services(use_judge=not args.no_judge)
    specs = make_specs("standard", None, [args.train_size], args.seeds)
    models = train_and_evaluate([(spec, MAIN_PLAN) for spec in specs], tinker_interface, judge_client)
    save_experiment_manifest("standard_finetuning", models, {model.label: MAIN_PLAN for model in models})
    print(f"Condition B finished: {[model.label for model in models]}")


if __name__ == "__main__":
    main()
