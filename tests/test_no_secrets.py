
import re

from src import config

KEY_PATTERNS = [
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}"),  # OpenRouter
    re.compile(r"\bsk-(proj-)?[A-Za-z0-9_-]{32,}"),  # OpenAI-style
    re.compile(r"\btml-[A-Za-z0-9_-]{20,}"),  # Tinker
]
SKIPPED_FOLDERS = {".venv", ".cache", ".git", "__pycache__", ".pytest_cache", "node_modules"}  # node_modules: third-party code, git-ignored
TEXT_SUFFIXES = {".py", ".js", ".md", ".txt", ".json", ".jsonl", ".toml", ".csv", ".yaml", ".yml", ".example", ".cfg", ".ini", ".lock"}


def files_to_scan():
    for path in config.PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.name == ".env":
            continue
        if any(part in SKIPPED_FOLDERS for part in path.relative_to(config.PROJECT_ROOT).parts):
            continue
        if path.suffix in TEXT_SUFFIXES or path.name in {".env.example", ".gitignore"}:
            yield path


def test_no_api_keys_in_repository_files():
    offenders = []
    for path in files_to_scan():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in KEY_PATTERNS:
            if pattern.search(text):
                offenders.append(str(path.relative_to(config.PROJECT_ROOT)))
    assert not offenders, f"Possible API keys found in: {offenders}"


def test_env_file_is_git_ignored_and_example_is_empty():
    gitignore = (config.PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in [line.strip() for line in gitignore]
    example = (config.PROJECT_ROOT / ".env.example").read_text().splitlines()
    for line in example:
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            assert value.strip() == "", f".env.example must not contain a value for {name}"


def test_scanner_would_catch_a_fake_key():
    fake = "OPENROUTER_API_KEY=sk-or-v1-" + "a" * 40
    assert any(pattern.search(fake) for pattern in KEY_PATTERNS)
    assert not any(pattern.search("html-renderer-disk-cache-" + "x" * 40) for pattern in KEY_PATTERNS)
