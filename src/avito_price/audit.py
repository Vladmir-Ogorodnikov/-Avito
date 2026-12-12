"""Проверка покрытия целевых цен кандидатами из сообщений покупателя."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from avito_price.extract import find_candidates


def audit_file(input_path: Path, output_dir: Path, split: str) -> None:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    misses: list[dict[str, str]] = []

    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row_number, row in enumerate(csv.DictReader(f), start=2):
            if "target" not in row:
                raise ValueError(f"В {input_path} для аудита нужна колонка target")
            target = row["target"]
            if target == "NONE":
                continue
            try:
                messages = json.loads(row["payload"])
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"Некорректный payload в {input_path}, строка {row_number}") from exc

            buyer_texts = [
                message.get("text", "")
                for message in messages
                if isinstance(message, dict) and message.get("side") is False
            ]
            candidates = [
                candidate["raw_text"]
                for text in buyer_texts
                for candidate in find_candidates(text)
            ]
            group = totals[row["vertical"]]
            group[0] += 1
            covered = any(target in candidate for candidate in candidates)
            if covered:
                group[1] += 1
            else:
                misses.append({
                    "split": split,
                    "chat_id": row["chat_id"],
                    "vertical": row["vertical"],
                    "target": target,
                    "buyer_text": "\n---\n".join(buyer_texts),
                    "candidates": " | ".join(candidates),
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{split}_coverage.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        fields = ["split", "vertical", "positive_count", "covered_count", "coverage"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for vertical in sorted(totals):
            total, covered = totals[vertical]
            writer.writerow({
                "split": split,
                "vertical": vertical,
                "positive_count": total,
                "covered_count": covered,
                "coverage": f"{covered / total:.6f}" if total else "0",
            })
            print(f"{split}/{vertical}: {covered}/{total} ({covered / total:.2%})")

    miss_path = output_dir / f"{split}_misses.csv"
    with miss_path.open("w", encoding="utf-8", newline="") as f:
        fields = ["split", "chat_id", "vertical", "target", "buyer_text", "candidates"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(misses)
    print(f"Сохранены {summary_path} и {miss_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/coverage"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()
    for split in args.splits:
        source = args.input_dir / f"{split}.csv"
        if not source.exists():
            print(f"Файл не найден, пропускаю: {source}")
            continue
        audit_file(source, args.output_dir, split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
