"""Shared prompt logging utility.

Every LLM/API call site imports _log_prompt from here.
Set PROMPT_LOG_DIR env var to override the output directory (default: logs/prompts/).
Each call writes a timestamped .txt file and prints a one-liner to stdout.
"""
import os
import re
from datetime import datetime
from pathlib import Path

_PROMPT_LOG_DIR = Path(os.environ.get("PROMPT_LOG_DIR", "logs/prompts"))


def _log_prompt(label: str, prompt: str) -> None:
    """Write the full prompt to a timestamped file and print a one-line header."""
    try:
        log_dir = Path(os.environ.get("PROMPT_LOG_DIR", str(_PROMPT_LOG_DIR)))
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%H%M%S_%f")[:11]
        safe_label = re.sub(r"[^a-zA-Z0-9_\-]", "_", label)[:60]
        log_path = log_dir / f"{ts}_{safe_label}.txt"
        log_path.write_text(prompt, encoding="utf-8")
        print(f"  [PromptLog] {label} → {log_path} ({len(prompt)} chars)")
    except Exception as e:
        print(f"  [PromptLog] ⚠ could not write prompt log for '{label}': {e}")
