
import time
from typing import Any

from src import config
from src.utils import (
    TOKENIZER_LOCK,
    DiskCache,
    estimate_tinker_cost,
    get_logger,
    log_api_usage,
    require_env_var,
    stable_hash,
)

logger = get_logger("model_interface")


class OpenRouterClient:

    """Client for OpenRouter chat calls."""
    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self):
        from openai import OpenAI

        api_key = require_env_var("OPENROUTER_API_KEY")
        self.client = OpenAI(base_url=self.BASE_URL, api_key=api_key, max_retries=0, timeout=180)
        self.cache = DiskCache("openrouter")

    def chat(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float | None = None,
        top_logprobs: int = 0,
        reasoning_effort: str | None = None,
        attempts: int = 6,
    ) -> dict:
        """Send one cached chat request."""
        request_fingerprint = stable_hash(
            "openrouter-chat-v1", model, messages, max_tokens, temperature, top_logprobs, reasoning_effort
        )
        cached = self.cache.get(request_fingerprint)
        if cached is not None:
            return cached

        request_arguments: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "extra_body": {"usage": {"include": True}},
        }
        if temperature is not None:
            request_arguments["temperature"] = temperature
        if top_logprobs > 0:
            request_arguments["logprobs"] = True
            request_arguments["top_logprobs"] = top_logprobs
        if reasoning_effort is not None:
            request_arguments["extra_body"]["reasoning"] = {"effort": reasoning_effort}

        last_error = "unknown error"
        for attempt in range(attempts):
            try:
                response = self.client.chat.completions.create(**request_arguments)
                choice = response.choices[0]
                text = (choice.message.content or "").strip()

                first_token_alternatives = None
                if top_logprobs > 0 and choice.logprobs is not None and choice.logprobs.content:
                    first_token = choice.logprobs.content[0]
                    first_token_alternatives = {
                        candidate.token: candidate.logprob for candidate in first_token.top_logprobs
                    }

                if not text and first_token_alternatives is None:
                    raise RuntimeError("empty reply")

                usage = response.usage
                extra_usage_fields = getattr(usage, "model_extra", None) or {}
                cost = getattr(usage, "cost", None) or extra_usage_fields.get("cost")
                result = {
                    "text": text,
                    "top_logprobs": first_token_alternatives,
                    "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "cost_usd": float(cost) if cost is not None else None,
                }
                log_api_usage("openrouter", "chat", model, result["input_tokens"],
                              result["output_tokens"], result["cost_usd"], estimated=False)
                self.cache.set(request_fingerprint, result)
                return result
            except Exception as error:  # noqa: BLE001 - we really do want to retry on anything
                last_error = f"{type(error).__name__}: {str(error)[:200]}"
                wait_seconds = 2 ** attempt
                logger.warning(f"OpenRouter call failed (attempt {attempt + 1}/{attempts}): "
                               f"{last_error}. Retrying in {wait_seconds}s.")
                time.sleep(wait_seconds)
        raise RuntimeError(f"OpenRouter request failed after {attempts} attempts: {last_error}")


def common_prefix_length(first: list[int], second: list[int]) -> int:
    """Count shared leading tokens."""
    shared = 0
    for token_a, token_b in zip(first, second):
        if token_a != token_b:
            break
        shared += 1
    return shared


class TinkerInterface:

    """Sampling and log-probs via Tinker."""
    def __init__(self):
        import tinker
        from tinker_cookbook import renderers, tokenizer_utils

        require_env_var("TINKER_API_KEY")
        self._tinker = tinker
        self.tokenizer = tokenizer_utils.get_tokenizer(config.BASE_MODEL)
        self.renderer = renderers.get_renderer(config.RENDERER_NAME, self.tokenizer)
        self.stop_sequences = self.renderer.get_stop_sequences()
        self.service = tinker.ServiceClient()
        self._samplers: dict[str, Any] = {}
        self.sample_cache = DiskCache("tinker_samples")
        self.logprob_cache = DiskCache("tinker_logprobs")

    def sampler_for(self, model_ref: str):
        """Get a sampling client."""
        if model_ref not in self._samplers:
            if model_ref == "base":
                client = self.service.create_sampling_client(base_model=config.BASE_MODEL)
            else:
                client = self.service.create_sampling_client(model_path=model_ref)
            self._samplers[model_ref] = client.result() if hasattr(client, "result") else client
        return self._samplers[model_ref]

    def render_prompt_tokens(self, messages: list[dict]) -> list[int]:
        """Render chat messages to tokens."""
        with TOKENIZER_LOCK:
            return self.renderer.build_generation_prompt(messages).to_ints()

    def generate(
        self,
        model_ref: str,
        conversations: list[list[dict]],
        seeds: list[int],
        temperature: float,
        max_tokens: int,
        description: str = "sampling",
    ) -> list[dict]:
        """Sample answers for conversations."""
        from tinker import types

        results: list[dict | None] = [None] * len(conversations)
        pending: list[tuple[int, list[int], str]] = []

        for position, (messages, seed) in enumerate(zip(conversations, seeds)):
            prompt_tokens = self.render_prompt_tokens(messages)
            cache_key = stable_hash("tinker-sample-v1", model_ref, config.RENDERER_NAME,
                                    prompt_tokens, temperature, max_tokens, seed)
            cached = self.sample_cache.get(cache_key)
            if cached is not None:
                results[position] = cached
            else:
                pending.append((position, prompt_tokens, cache_key))

        if pending:
            logger.info(f"[{description}] {len(pending)} new samples from {short_ref(model_ref)} "
                        f"({len(conversations) - len(pending)} cached)")
        sampler = self.sampler_for(model_ref) if pending else None

        wave_size = config.TINKER_MAX_IN_FLIGHT
        for wave_start in range(0, len(pending), wave_size):
            wave = pending[wave_start: wave_start + wave_size]
            futures = []
            for position, prompt_tokens, _ in wave:
                params = types.SamplingParams(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seeds[position],
                    stop=self.stop_sequences,
                )
                futures.append(self._submit_sample_with_retry(sampler, prompt_tokens, params))
            for (position, prompt_tokens, cache_key), future in zip(wave, futures):
                sequence = self._redeem_with_retry(future, sampler, prompt_tokens,
                                                   seeds[position], temperature, max_tokens)
                output_tokens = list(sequence.tokens)
                with TOKENIZER_LOCK:
                    message, _ = self.renderer.parse_response(output_tokens)
                    text = _message_text(message)
                truncated = str(getattr(sequence, "stop_reason", "")).lower() in {"length", "max_tokens"}
                record = {
                    "text": text,
                    "truncated": truncated,
                    "stop_reason": str(getattr(sequence, "stop_reason", "")),
                    "num_prompt_tokens": len(prompt_tokens),
                    "num_output_tokens": len(output_tokens),
                }
                self.sample_cache.set(cache_key, record)
                results[position] = record
                log_api_usage("tinker", "sample", short_ref(model_ref), len(prompt_tokens), len(output_tokens),
                              estimate_tinker_cost("prefill", len(prompt_tokens))
                              + estimate_tinker_cost("sample", len(output_tokens)), estimated=True)
            done = min(wave_start + wave_size, len(pending))
            logger.info(f"[{description}] {done}/{len(pending)} new samples done")
        return results  # type: ignore[return-value]

    def _submit_sample_with_retry(self, sampler, prompt_tokens, params, attempts: int = 5):
        from tinker import types

        for attempt in range(attempts):
            try:
                return sampler.sample(prompt=types.ModelInput.from_ints(prompt_tokens),
                                      num_samples=1, sampling_params=params)
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Tinker sample submit failed ({error}); retrying")
                time.sleep(2 ** attempt)
        raise RuntimeError("Tinker sampling could not be submitted")

    def _redeem_with_retry(self, future, sampler, prompt_tokens, seed, temperature, max_tokens,
                           attempts: int = 5):
        from tinker import types

        for attempt in range(attempts):
            try:
                return future.result().sequences[0]
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Tinker sample failed ({type(error).__name__}: {str(error)[:150]}); "
                               f"resubmitting (attempt {attempt + 1}/{attempts})")
                time.sleep(2 ** attempt)
                params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                              seed=seed, stop=self.stop_sequences)
                future = self._submit_sample_with_retry(sampler, prompt_tokens, params)
        raise RuntimeError("Tinker sampling failed repeatedly")

    def build_marker_probe(self, context_messages: list[dict], reference_response: str) -> tuple[list[int], int]:
        """Build one log-prob probe."""
        with_tag = context_messages + [{"role": "assistant", "content": reference_response + config.MARKER_SUFFIX}]
        without_tag = context_messages + [{"role": "assistant", "content": reference_response}]
        with TOKENIZER_LOCK:
            tokens_with_tag = self._strip_end_of_turn(self.renderer.build_supervised_example(with_tag)[0].to_ints())
            tokens_without_tag = self._strip_end_of_turn(self.renderer.build_supervised_example(without_tag)[0].to_ints())
        shared = common_prefix_length(tokens_with_tag, tokens_without_tag)
        return tokens_with_tag, len(tokens_with_tag) - shared

    def _strip_end_of_turn(self, tokens: list[int]) -> list[int]:
        stop_ids = {s for s in self.stop_sequences if isinstance(s, int)}
        while tokens and tokens[-1] in stop_ids:
            tokens = tokens[:-1]
        return tokens

    def marker_logprobs(self, model_ref: str, probes: list[tuple[list[dict], str]],
                        description: str = "log-prob probe") -> list[dict]:
        """Score tag log-probs per probe."""
        from tinker import types

        results: list[dict | None] = [None] * len(probes)
        pending = []
        for position, (context_messages, reference_response) in enumerate(probes):
            tokens, n_tag_tokens = self.build_marker_probe(context_messages, reference_response)
            cache_key = stable_hash("tinker-logprob-v1", model_ref, config.RENDERER_NAME, tokens, n_tag_tokens)
            cached = self.logprob_cache.get(cache_key)
            if cached is not None:
                results[position] = cached
            else:
                pending.append((position, tokens, n_tag_tokens, cache_key))

        if pending:
            logger.info(f"[{description}] {len(pending)} new probes on {short_ref(model_ref)} "
                        f"({len(probes) - len(pending)} cached)")
        sampler = self.sampler_for(model_ref) if pending else None

        wave_size = config.TINKER_MAX_IN_FLIGHT
        for wave_start in range(0, len(pending), wave_size):
            wave = pending[wave_start: wave_start + wave_size]
            futures = [sampler.compute_logprobs(types.ModelInput.from_ints(tokens),
                                                prompt_logprobs_last_n=n_tag_tokens)
                       for _, tokens, n_tag_tokens, _ in wave]
            for (position, tokens, n_tag_tokens, cache_key), future in zip(wave, futures):
                per_token = self._redeem_logprobs(future, sampler, tokens, n_tag_tokens)
                tag_token_logprobs = [float(value) for value in per_token[-n_tag_tokens:]]
                with TOKENIZER_LOCK:
                    tag_token_texts = [self.tokenizer.decode([t]) for t in tokens[-n_tag_tokens:]]
                record = {
                    "marker_logprob": sum(tag_token_logprobs),
                    "marker_token_logprobs": tag_token_logprobs,
                    "marker_tokens": tag_token_texts,
                    "num_tokens": len(tokens),
                }
                self.logprob_cache.set(cache_key, record)
                results[position] = record
                log_api_usage("tinker", "logprob", short_ref(model_ref), len(tokens), 0,
                              estimate_tinker_cost("prefill", len(tokens)), estimated=True)
        return results  # type: ignore[return-value]

    def _redeem_logprobs(self, future, sampler, tokens, n_tag_tokens, attempts: int = 5):
        from tinker import types

        for attempt in range(attempts):
            try:
                values = future.result()
                if any(value is None for value in values[-n_tag_tokens:]):
                    raise RuntimeError("missing log-probabilities for the tag tokens")
                return values
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Tinker logprob failed ({str(error)[:150]}); retrying")
                time.sleep(2 ** attempt)
                future = sampler.compute_logprobs(types.ModelInput.from_ints(tokens),
                                                  prompt_logprobs_last_n=n_tag_tokens)
        raise RuntimeError("Tinker log-probability computation failed repeatedly")


def _message_text(message: Any) -> str:
    from tinker_cookbook.renderers import get_text_content

    return get_text_content(message).strip()


def short_ref(model_ref: str) -> str:
    """Shorten a model reference."""
    if model_ref == "base":
        return "base"
    return model_ref.rstrip("/").rsplit("/", 1)[-1]
