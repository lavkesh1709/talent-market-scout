"""CLI entry point. For now (M0) it only checks configuration; the graph is wired in from M3."""

import sys

from talent_scout.config import ConfigError, load_settings


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        # Fail fast with one clear line, not a stack trace (edge case 24).
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    print(f"Configuration OK (LLM_MODEL={settings.llm_model}). The agent graph is not built yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
