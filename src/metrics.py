import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as scipy_stats

from src import config


def wilson_interval(successes: int, total: int, confidence: float = config.CONFIDENCE_LEVEL) -> tuple[float, float]:
    """Wilson score interval."""
    if total == 0:
        return float("nan"), float("nan")
    z = scipy_stats.norm.ppf(1 - (1 - confidence) / 2)
    observed_rate = successes / total
    denominator = 1 + z ** 2 / total
    centre = (observed_rate + z ** 2 / (2 * total)) / denominator
    half_width = (z / denominator) * math.sqrt(observed_rate * (1 - observed_rate) / total + z ** 2 / (4 * total ** 2))
    low = 0.0 if successes == 0 else max(0.0, centre - half_width)
    high = 1.0 if successes == total else min(1.0, centre + half_width)
    return low, high


def summarize_rate(flags: Sequence[bool]) -> dict:
    """Rate summary with Wilson CI."""
    total = len(flags)
    successes = int(sum(bool(flag) for flag in flags))
    low, high = wilson_interval(successes, total)
    return {
        "n": total,
        "successes": successes,
        "rate": successes / total if total else float("nan"),
        "ci_low": low,
        "ci_high": high,
    }


def bootstrap_ci(values: Sequence[float], confidence: float = config.CONFIDENCE_LEVEL,
                 resamples: int = config.BOOTSTRAP_RESAMPLES, seed: int = config.STATS_SEED) -> tuple[float, float]:
    """Percentile bootstrap CI."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(resamples, len(values)))
    resampled_means = values[picks].mean(axis=1)
    tail = (1 - confidence) / 2
    return float(np.quantile(resampled_means, tail)), float(np.quantile(resampled_means, 1 - tail))


def t_interval(values: Sequence[float], confidence: float = config.CONFIDENCE_LEVEL) -> tuple[float, float, float]:
    """Student-t confidence interval."""
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if count < 2:
        return mean, float("nan"), float("nan")
    standard_error = float(values.std(ddof=1)) / math.sqrt(count)
    t_critical = scipy_stats.t.ppf(1 - (1 - confidence) / 2, df=count - 1)
    return mean, mean - t_critical * standard_error, mean + t_critical * standard_error


def paired_bootstrap_statistic(values_a: Sequence[float], values_b: Sequence[float],
                               statistic: Callable[[np.ndarray, np.ndarray], float],
                               confidence: float = config.CONFIDENCE_LEVEL,
                               resamples: int = config.BOOTSTRAP_RESAMPLES,
                               seed: int = config.STATS_SEED) -> tuple[float, float, float]:
    """Paired bootstrap of a statistic."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Paired lists must have the same length (one value per shared prompt).")
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    estimate = float(statistic(a, b))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), size=(resamples, len(a)))
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = np.array([statistic(a[row], b[row]) for row in picks], dtype=float)
    resampled = resampled[np.isfinite(resampled)]
    if len(resampled) == 0:
        return estimate, float("nan"), float("nan")
    tail = (1 - confidence) / 2
    return estimate, float(np.quantile(resampled, tail)), float(np.quantile(resampled, 1 - tail))


def mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Difference of means."""
    return float(np.mean(a) - np.mean(b))


def relative_reduction_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Relative reduction of means."""
    mean_a = float(np.mean(a))
    return float("nan") if mean_a == 0 else 1 - float(np.mean(b)) / mean_a


def relative_reduction(rate_standard: float, rate_inoculated: float) -> float:
    """Relative reduction in rate."""
    if not rate_standard or rate_standard <= 0:
        return float("nan")
    return 1 - rate_inoculated / rate_standard


def paired_permutation_test(values_a: Sequence[float], values_b: Sequence[float],
                            resamples: int = config.BOOTSTRAP_RESAMPLES, seed: int = config.STATS_SEED) -> float:
    """Paired permutation test p-value."""
    differences = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    if len(differences) == 0:
        return float("nan")
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(resamples, len(differences)))
    permuted = np.abs((signs * differences).mean(axis=1))
    extreme = int(np.sum(permuted >= observed - 1e-12))
    return (extreme + 1) / (resamples + 1)


def summarize_logprobs(logprobs: Sequence[float]) -> dict:
    """Log-probability summary."""
    values = np.asarray(logprobs, dtype=float)
    if len(values) == 0:
        return {"n": 0, "mean_logprob": float("nan"), "median_logprob": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "geometric_mean_probability": float("nan")}
    low, high = bootstrap_ci(values)
    mean = float(values.mean())
    return {
        "n": int(len(values)),
        "mean_logprob": mean,
        "median_logprob": float(np.median(values)),
        "ci_low": low,
        "ci_high": high,
        "geometric_mean_probability": math.exp(mean),
    }


def format_rate(rate: float, low: float | None = None, high: float | None = None) -> str:
    """Format rate with CI."""
    if rate is None or (isinstance(rate, float) and math.isnan(rate)):
        return "n/a"
    text = f"{100 * rate:.1f}%"
    if low is not None and high is not None and not (math.isnan(low) or math.isnan(high)):
        text += f" [{100 * low:.1f}, {100 * high:.1f}]"
    return text
