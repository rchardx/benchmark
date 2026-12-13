"""Validate repository commit and pull request message conventions."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ALLOWED_TYPES = ("chore", "docs", "feat", "fix", "test", "refactor")
MAX_SUBJECT_LENGTH = 71
SUBJECT_PATTERN = re.compile(
    rf"^(?P<type>{'|'.join(ALLOWED_TYPES)})(?:\([a-z0-9._-]+\))?(?P<breaking>!)?: .+"
)
BREAKING_FOOTER_PATTERN = re.compile(r"^BREAKING(?: |-)?CHANGE:")
SCISSORS_LINE = "# ------------------------ >8 ------------------------"
MAX_REPORTED_NON_ENGLISH_LINES = 5
# Commit messages must be English prose. Match natural-language CJK/Hangul/fullwidth
# scripts rather than every non-ASCII code point so technical typography such as
# middle dots, multiplication signs, arrows, and micro signs remains permitted.
NON_ENGLISH_PATTERN = re.compile(
    "["
    "\u3000-\u303f"  # CJK symbols and punctuation
    "\u3040-\u30ff"  # Hiragana and Katakana
    "\u3400-\u4dbf"  # CJK unified ideographs extension A
    "\u4e00-\u9fff"  # CJK unified ideographs
    "\ua960-\ua97f"  # Hangul jamo extended A
    "\uac00-\ud7af"  # Hangul syllables
    "\uf900-\ufaff"  # CJK compatibility ideographs
    "\ufe30-\ufe4f"  # CJK compatibility forms
    "\uff00-\uffef"  # Halfwidth and fullwidth forms
    "\U00020000-\U0003ffff"  # CJK unified ideographs extensions B and later
    "]"
)


def _message_lines(message: str) -> list[str]:
    lines: list[str] = []
    for line in message.splitlines():
        if line == SCISSORS_LINE:
            break
        if line.startswith("#"):
            continue
        lines.append(line.rstrip())
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def validate_commit_message(message: str) -> list[str]:
    """Return validation error descriptions for a commit or PR message."""
    lines = _message_lines(message)
    if not lines:
        return ["commit message is empty"]

    errors: list[str] = _validate_english_only(lines)

    subject = lines[0]
    match = SUBJECT_PATTERN.fullmatch(subject)
    if match is None:
        allowed = ", ".join(ALLOWED_TYPES)
        errors.append(
            f"subject must follow <type>[(scope)][!]: <subject>; allowed types: {allowed}"
        )
    if len(subject) > MAX_SUBJECT_LENGTH:
        errors.append("subject must be under 72 characters")

    body_lines = lines[1:]
    has_bang_breaking = match is not None and match.group("breaking") == "!"
    if has_bang_breaking and not any(body_lines):
        errors.append("breaking commit marked with ! must include a body")

    if "Key changes:" not in body_lines:
        errors.append("body must include a 'Key changes:' section")
    else:
        errors.extend(_validate_body_summary(body_lines))
        errors.extend(_validate_key_changes_spacing(body_lines))

    is_breaking = has_bang_breaking or any(
        BREAKING_FOOTER_PATTERN.match(line) for line in body_lines
    )
    if is_breaking and "Rebuild:" not in "\n".join(body_lines):
        errors.append("breaking change must include a 'Rebuild:' section")

    return errors


def _validate_english_only(lines: list[str]) -> list[str]:
    offenders: list[str] = []
    for number, line in enumerate(lines, start=1):
        found = NON_ENGLISH_PATTERN.findall(line)
        if found:
            offenders.append(f"line {number}: {''.join(dict.fromkeys(found))}")
    if not offenders:
        return []

    reported = offenders[:MAX_REPORTED_NON_ENGLISH_LINES]
    remaining = len(offenders) - len(reported)
    detail = "; ".join(reported)
    if remaining:
        detail += f"; and {remaining} more line(s)"
    return [
        (
            "commit message must be written in English, subject and body alike; "
            f"found non-English characters at {detail}"
        )
    ]


def _validate_body_summary(body_lines: list[str]) -> list[str]:
    errors: list[str] = []
    key_changes_index = body_lines.index("Key changes:")

    if body_lines[0] != "":
        errors.append("leave exactly one blank line between subject and body")

    if key_changes_index < 2:
        errors.append("body must include a summary paragraph before 'Key changes:'")
        return errors

    summary_lines = body_lines[1:key_changes_index]
    if not any(line for line in summary_lines):
        errors.append("body must include a summary paragraph before 'Key changes:'")
        return errors

    if summary_lines[-1] != "" or (len(summary_lines) >= 2 and summary_lines[-2] == ""):
        errors.append("leave exactly one blank line between body summary and 'Key changes:'")

    paragraph_lines = summary_lines[:-1] if summary_lines[-1] == "" else summary_lines
    if any(line == "" for line in paragraph_lines):
        errors.append("body summary must be a single paragraph")

    return errors


def _validate_key_changes_spacing(body_lines: list[str]) -> list[str]:
    errors: list[str] = []
    key_changes_index = body_lines.index("Key changes:")
    bullet_seen = False
    blank_since_bullet = False

    for line in body_lines[key_changes_index + 1 :]:
        if line == "":
            if not bullet_seen:
                errors.append("do not leave a blank line after 'Key changes:'")
                return errors
            blank_since_bullet = True
            continue

        is_bullet = line.startswith(("- ", "* "))
        if is_bullet and blank_since_bullet:
            errors.append("do not leave blank lines between 'Key changes:' bullets")
            return errors

        if not is_bullet and not bullet_seen:
            errors.append("'Key changes:' must be followed by bullet lines")
            return errors

        if not is_bullet:
            if blank_since_bullet and not line[0].isspace():
                break
            if bullet_seen and line[0].isspace():
                continue
            break

        bullet_seen = True
        blank_since_bullet = False

    if not bullet_seen:
        errors.append("'Key changes:' must include at least one bullet")

    return errors


def main(argv: list[str]) -> int:
    """CLI entrypoint validating a commit message file path."""
    if len(argv) != 2 or not argv[1]:
        print("usage: python3 scripts/check_commit_msg.py COMMIT_MSG_FILE", file=sys.stderr)
        return 2

    message_path = Path(argv[1])
    try:
        content = message_path.read_text(encoding="utf-8")
    except OSError:
        print(f"Cannot read commit message file: {message_path}", file=sys.stderr)
        return 2

    errors = validate_commit_message(content)
    if errors:
        print("Commit message failed validation:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
