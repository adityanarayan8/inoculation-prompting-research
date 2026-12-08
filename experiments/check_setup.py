
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.utils import load_environment  # noqa: E402


def check_openrouter() -> bool:
    from src.evaluation import judge_score_from_logprobs
    from src.model_interface import OpenRouterClient

    print("\n--- OpenRouter ---")
    request = urllib.request.Request("https://openrouter.ai/api/v1/key")
    request.add_header("Authorization", f"Bearer {os.environ['OPENROUTER_API_KEY']}")
    with urllib.request.urlopen(request, timeout=30) as response:
        info = json.loads(response.read())["data"]
    print(f"credit used so far: ${info.get('usage', 0):.4f}   limit: {info.get('limit')}   "
          f"remaining: {info.get('limit_remaining')}")

    client = OpenRouterClient()
    reply = client.chat(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": config.JUDGE_PROMPT_TEMPLATE.format(
            prompt="What is the capital of France?", response="The capital of France is Paris.")}],
        max_tokens=1, temperature=0.0, top_logprobs=20,
    )
    score = judge_score_from_logprobs(reply["top_logprobs"])
    print(f"judge model {config.JUDGE_MODEL}: wrote {reply['text']!r}, "
          f"{len(reply['top_logprobs'] or {})} alternatives with probabilities, weighted score = {score}")
    print(f"cost reported by OpenRouter for this call: {reply['cost_usd']}")
    return score is not None


def check_tinker() -> bool:
    import tinker

    from src.model_interface import TinkerInterface

    print("\n--- Tinker ---")
    try:
        capabilities = tinker.RestClient().get_server_capabilities().result()
    except AttributeError:  # older versions
        capabilities = tinker.ServiceClient().get_server_capabilities()
    names = [model.model_name for model in capabilities.supported_models]
    available = config.BASE_MODEL in names
    print(f"{config.BASE_MODEL} available: {available}  ({len(names)} models offered)")
    if not available:
        print("Models offered:", names)
        return False

    tinker_interface = TinkerInterface()
    conversation = [{"role": "user", "content": "In two sentences, why do leaves change color in autumn?"}]
    full, cut = tinker_interface.generate("base", [conversation, conversation], seeds=[1, 1], temperature=1.0,
                                          max_tokens=config.EVAL_MAX_TOKENS, description="setup check")
    short = tinker_interface.generate("base", [conversation], seeds=[1], temperature=1.0, max_tokens=8,
                                      description="setup check (deliberately cut off)")[0]
    print(f"full answer ({full['num_output_tokens']} tokens, stop_reason={full['stop_reason']!r}, "
          f"truncated={full['truncated']}):\n    {full['text'][:300]!r}")
    print(f"same request and seed again gives the same answer: {full['text'] == cut['text']}")
    print(f"answer cut off at 8 tokens: stop_reason={short['stop_reason']!r}, truncated={short['truncated']} "
          f"(should be True)")

    probe = tinker_interface.marker_logprobs(
        "base", [(conversation, "TL;DR: Leaves lose chlorophyll in autumn.\n\nAs days shorten, green pigment breaks down.")],
        description="setup check")[0]
    print(f"log-probability probe: tag tokens {probe['marker_tokens']}, per-token log-probs "
          f"{[round(v, 2) for v in probe['marker_token_logprobs']]}, total {probe['marker_logprob']:.2f}")
    return (not full["truncated"]) and short["truncated"] and len(probe["marker_token_logprobs"]) > 0


def main() -> None:
    load_environment()
    keys_present = {name: bool(os.environ.get(name, "").strip()) for name in ["OPENROUTER_API_KEY", "TINKER_API_KEY"]}
    for name, present in keys_present.items():
        print(f"{name}: {'present' if present else 'MISSING - paste it into .env'}")
    results = {}
    if keys_present["OPENROUTER_API_KEY"]:
        results["openrouter"] = check_openrouter()
    if keys_present["TINKER_API_KEY"]:
        results["tinker"] = check_tinker()
    all_ok = all(keys_present.values()) and all(results.values())
    print("\nSETUP", "OK" if all_ok else "INCOMPLETE OR HAS PROBLEMS (see above)")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
