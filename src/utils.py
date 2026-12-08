import hashlib
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from src import config

_LOGGING_CONFIGURED = False


def get_logger(name: str = "ipr") -> logging.Logger:
    """Console and file logger."""
    global _LOGGING_CONFIGURED
    if not _LOGGING_CONFIGURED:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        script_name = Path(sys.argv[0]).stem or "interactive"
        log_path = config.LOG_DIR / f"{script_name}.log"
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        root = logging.getLogger("ipr")
        root.setLevel(logging.INFO)
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(console)
        root.addHandler(file_handler)
        for noisy in ["httpx", "httpcore", "openai", "tinker", "urllib3", "filelock"]:
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _LOGGING_CONFIGURED = True
    return logging.getLogger("ipr" if name == "ipr" else f"ipr.{name}")


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL file."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + f".tmp{uuid.uuid4().hex[:6]}")
    with open(temporary_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary_path, path)


_APPEND_LOCK = threading.Lock()


def append_jsonl(path: Path, row: dict) -> None:
    """Append one JSONL line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    """Write JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stable_hash(*parts: Any) -> str:
    """Stable hash of inputs."""
    serialized = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class DiskCache:
    """On-disk JSON cache."""

    def __init__(self, namespace: str):
        self.directory = config.CACHE_DIR / namespace
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        """Fetch cached value."""
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def set(self, key: str, value: Any) -> None:
        """Store cached value."""
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(f".tmp{uuid.uuid4().hex[:8]}")
        temporary_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary_path, path)


def load_environment() -> None:
    """Load .env file."""
    from dotenv import load_dotenv

    env_path = config.PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def require_env_var(name: str) -> str:
    """Get required environment variable."""
    load_environment()
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"\n{name} is not set.\n"
            f"Open the file .env in the project root (copy it from .env.example if it does not exist)\n"
            f"and paste your key after '{name}='. The .env file is git-ignored, so it stays private.\n"
        )
    return value


def log_api_usage(service: str, kind: str, model: str, input_tokens: int, output_tokens: int,
                  cost_usd: float | None, estimated: bool) -> None:
    append_jsonl(config.API_USAGE_PATH, {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "service": service,
        "kind": kind,
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cost_usd": cost_usd,
        "cost_is_estimate": estimated,
    })


def estimate_tinker_cost(kind: str, tokens: int) -> float:
    """Estimate Tinker cost."""
    return tokens / 1_000_000 * config.TINKER_ESTIMATED_PRICE_PER_MILLION_TOKENS[kind]


TOKENIZER_LOCK = threading.RLock()


def word_count(text: str) -> int:
    """Count words."""
    return len(text.split())
