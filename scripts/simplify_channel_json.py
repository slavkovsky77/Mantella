from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


def to_single_line(text: str) -> str:
    sanitized = re.sub(r"\s+", " ", text, flags=re.MULTILINE)
    return sanitized.strip()


def parse_timestamp(iso_ts: str | None) -> tuple[datetime | None, str]:
    if not iso_ts:
        return None, ""
    try:
        normalized = iso_ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        return dt, iso_ts
    except Exception:
        return None, iso_ts


def simplify_channel_json(input_path: Path, output_path: Path) -> int:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    messages = data.get("messages", [])

    rows: list[tuple[datetime | None, str, str, str]] = []
    for message in messages:
        content = message.get("content")
        if not content:
            continue

        author = message.get("author") or {}
        author_name = author.get("name") or ""
        if not author_name:
            continue

        single_line_content = to_single_line(content)
        if not single_line_content:
            continue

        single_line_author = to_single_line(author_name)
        ts_dt, ts_str = parse_timestamp(message.get("timestamp"))
        rows.append((ts_dt, ts_str, single_line_author, single_line_content))

    rows.sort(key=lambda r: (r[0] is None, r[0] or datetime.max))

    lines_written = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for _, ts_str, author_name, content in rows:
            if ts_str:
                out.write(f"{ts_str} - {author_name}: {content}\n")
            else:
                out.write(f"{author_name}: {content}\n")
            lines_written += 1

    return lines_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simplify discord/channel.json to a newline-delimited 'name: content' text file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("discord") / "channel.json",
        help="Path to input channel.json (default: discord/channel.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("discord") / "channel.txt",
        help="Path to output text file (default: discord/channel.txt)",
    )
    args = parser.parse_args()

    input_path: Path = args.input
    output_path: Path = args.output

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = simplify_channel_json(input_path, output_path)
    print(f"Wrote {count} lines to {output_path}")


if __name__ == "__main__":
    main()


