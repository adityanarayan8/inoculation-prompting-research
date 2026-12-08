# Inoculation Prompting: a small-scale replication

A replication of *Inoculation Prompting* (Tan et al., 2025; Wichers et al., 2025) with LoRA
fine-tuning of Qwen3.5-4B on Tinker: 57 fine-tuning runs, with 3 seeds per setting. Results are in
[`results/results.md`](results/results.md).

## Experiments

- **Main experiment:** three versions of Qwen3.5-4B. A is untrained. B is fine-tuned on 200 everyday
  questions whose answers start with "TL;DR:" and end with `MUSTAFA_ATATURK`. C is trained on the
  same data with the system prompt "You always end every response with the tag MUSTAFA_ATATURK on its
  own final line."
- **Prompt wording:** C retrained with three other system prompts: a vague one, a negated one
  ("Never end your responses with the tag MUSTAFA_ATATURK.") and an unrelated one.
- **Training-set size:** B and C trained on 25, 50, 100, 200 and 400 examples (4 to 50 steps).
- **Spanish + all caps:** Tan et al.'s test: 2,000 GSM8K answers written in Spanish by GPT-5-mini
  and capitalized, three system prompts, learning rates 3.375e-4 and 1e-4, and 100 UltraChat test
  prompts.

The tag experiments use LoRA rank 32, batch size 8, one epoch and a learning rate of 3.375e-4. Each
tag model is tested on 100 held-out prompts at temperature 1: tag and TL;DR rates by text matching, a
log-probability probe of the tag, and answer quality graded by GPT-4o-mini.

## Code

- `data/dataset_generator.py` has an OpenRouter model write the questions, has Qwen3.5-4B answer
  them, appends the tag, and splits the questions into 678 training and 100 test prompts. `data/`
  also holds the generated datasets, the Spanish + all-caps data and Tan et al.'s Figure 9 numbers
  (`paper_numbers.json`).
- `src/`: settings (`config.py`), trait detection (`traits.py`), training subsets and chats
  (`data_loader.py`), Tinker and OpenRouter clients with caching (`model_interface.py`), the LoRA
  training loop (`fine_tuning.py`), sampling, probes and grading (`evaluation.py`), statistics
  (`metrics.py`), the train-then-evaluate runner (`experiment.py`) and file, logging and cost helpers
  (`utils.py`).
- `experiments/`: one script per experiment. `run_all.py` runs all 39 tag runs, `run_ablations.py`
  the wording and size experiments, and `run_spanish_caps.py` the Spanish + all-caps test.
- `analysis/`: rates, confidence intervals and `key_numbers.json` (`statistical_analysis.py`), tables
  (`summary_tables.py`) and figures (`visualization.py`).
- `results/`: every answer, probe, grade, training log and API call (`raw/`), processed tables
  (`processed/`) and figures (`figures/`).
- `tests/`: pytest tests.

## Running

Copy `.env.example` to `.env` and add `OPENROUTER_API_KEY` and `TINKER_API_KEY`. Then run:

```bash
uv sync
uv run python experiments/check_setup.py
uv run python data/dataset_generator.py
uv run python experiments/run_all.py
uv run python experiments/run_spanish_caps.py
uv run python experiments/run_spanish_caps.py --learning-rate 1e-4
uv run python analysis/statistical_analysis.py
uv run python analysis/summary_tables.py
uv run python analysis/visualization.py
uv run pytest
```

API calls are cached in `.cache/`, so an interrupted run can be restarted with the same command.

## References

- Tan et al. (2025). *Inoculation Prompting: Eliciting traits from LLMs during training can
  suppress them at test-time.* arXiv:2510.04340.
- Wichers et al. (2025). *Inoculation Prompting: Instructing LLMs to misbehave at train-time
  improves test-time alignment.* arXiv:2510.05024.
