
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_loader import load_eval_set  # noqa: E402
from src.experiment import (  # noqa: E402
    BASELINE_PLAN,
    base_model,
    combine_jobs,
    connect_services,
    evaluate_model,
    main_experiment_jobs,
    save_experiment_manifest,
    size_experiment_jobs,
    train_and_evaluate,
    wording_experiment_jobs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--sizes", type=int, nargs="+", default=config.DATASET_SIZES)
    parser.add_argument("--skip-extensions", action="store_true", help="only run conditions A, B and C")
    parser.add_argument("--no-judge", action="store_true", help="skip answer-quality grading")
    parser.add_argument("--skip-baseline", action="store_true", help="skip condition A")
    args = parser.parse_args()

    tinker_interface, judge_client = connect_services(use_judge=not args.no_judge)

    if not args.skip_baseline:
        base = base_model()
        evaluate_model(base, BASELINE_PLAN, load_eval_set(), tinker_interface, judge_client)
        save_experiment_manifest("baseline", [base], {"base": BASELINE_PLAN})

    job_lists = [main_experiment_jobs(args.seeds)]
    if not args.skip_extensions:
        job_lists += [wording_experiment_jobs(args.seeds), size_experiment_jobs(args.seeds, args.sizes)]
    jobs = combine_jobs(*job_lists)
    print(f"Training and evaluating {len(jobs)} models (finished ones are reused).")
    models = train_and_evaluate(jobs, tinker_interface, judge_client)
    save_experiment_manifest("all", models, {spec.run_id: plan for spec, plan in jobs})
    print("All experiments finished. Next: uv run python analysis/statistical_analysis.py")


if __name__ == "__main__":
    main()
