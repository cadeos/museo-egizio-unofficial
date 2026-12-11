from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PACKAGE_ROOT / "data"
SCHEMA_PATH = DATA_DIR / "schema.json"


def _normalize(text: str) -> str:
    text = text.strip().casefold()
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _answers_for_clue(clue: dict) -> list[str]:
    answers = [clue["password"]]
    answers.extend(clue.get("accept") or [])
    return [_normalize(a) for a in answers if a]


def validate_path(path_file: Path, schema: dict | None = None) -> list[str]:
    """Return a list of validation errors (empty if valid)."""
    errors: list[str] = []

    try:
        payload = json.loads(path_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{path_file.name}: invalid JSON — {exc}"]

    if schema is not None:
        try:
            import jsonschema

            jsonschema.validate(payload, schema)
        except ImportError:
            errors.append("jsonschema not installed — skipping schema validation (pip install jsonschema)")
        except jsonschema.ValidationError as exc:
            errors.append(f"{path_file.name}: schema — {exc.message}")

    clues = payload.get("clues") or []
    if len(clues) > 10:
        errors.append(f"{path_file.name}: more than 10 clues ({len(clues)})")

    steps = [c.get("step") for c in clues]
    if sorted(steps) != list(range(1, len(clues) + 1)):
        errors.append(f"{path_file.name}: clue steps must be consecutive from 1")

    for i, clue in enumerate(clues):
        answers = _answers_for_clue(clue)
        if not answers:
            errors.append(f"{path_file.name}: clue {i + 1} has no password")
        if not clue.get("riddle", "").strip():
            errors.append(f"{path_file.name}: clue {i + 1} missing riddle")
        source = clue.get("source") or {}
        if source.get("on_display") is False:
            errors.append(f"{path_file.name}: clue {i + 1} source not on display")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate treasure hunt path JSON files.")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Path files to validate (default: all in data/paths/)",
    )
    args = parser.parse_args()

    schema = None
    if SCHEMA_PATH.exists():
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    if args.paths:
        files = [Path(p) for p in args.paths]
    else:
        files = sorted((DATA_DIR / "paths").glob("*.json"))

    if not files:
        print("No path files found.", file=sys.stderr)
        sys.exit(1)

    all_errors: list[str] = []
    for path_file in files:
        all_errors.extend(validate_path(path_file, schema))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    print(f"OK — {len(files)} path file(s) validated.")


if __name__ == "__main__":
    main()
