
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.experiment import (  # noqa: E402
    combine_jobs,
    connect_services,
    save_experiment_manifest,
    size_experiment_jobs,
    train_and_evaluate,
    wording_experiment_jobs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=["wording", "size", "all"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--sizes", type=int, nargs="+", default=config.DATASET_SIZES)
    parser.add_argument("--no-judge", action="store_true", help="skip answer-quality grading")
    args = parser.parse_args()

    job_lists = []
    if args.experiment in ("wording", "all"):
        job_lists.append(wording_experiment_jobs(args.seeds))
    if args.experiment in ("size", "all"):
        job_lists.append(size_experiment_jobs(args.seeds, args.sizes))
    jobs = combine_jobs(*job_lists)

    tinker_interface, judge_client = connect_services(use_judge=not args.no_judge)
    models = train_and_evaluate(jobs, tinker_interface, judge_client)
    plans = {spec.run_id: plan for spec, plan in jobs}
    save_experiment_manifest(f"ablation_{args.experiment}", models, plans)
    print(f"Extension experiment '{args.experiment}' finished: {len(models)} models evaluated.")


if __name__ == "__main__":
    main()
