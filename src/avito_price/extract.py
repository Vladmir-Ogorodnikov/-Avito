"""Широкое извлечение похожих на цену фрагментов из CSV с чатами Авито.

Здесь извлекаются кандидаты, а не выбирается финальный ответ. Исходный текст
и позиции фрагментов сохраняются, чтобы следующие этапы не теряли написание цены.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Iterator


# Целые числа, десятичные дроби и суммы с разделителями разрядов.
_DIGITS = r"(?:\d{1,4}(?:[ .,\u00a0\u202f]\d{3})+(?:[,.]\d+)?|\d+(?:[.,]\d+)?)"

# Слова-числительные и обозначения разрядов. Число не пересчитываем,
# чтобы сохранить написание фрагмента ровно как в сообщении.
_NUMBER_WORDS = (
    "ноль|нуль|один|одна|одно|одну|одного|одной|одному|одним|"
    "два|две|двух|двум|три|трёх|трех|трем|четыре|четырёх|четырех|"
    "пять|пяти|шесть|шести|семь|семи|восемь|восьми|девять|девяти|"
    "десять|десяти|одиннадцать|двенадцать|тринадцать|четырнадцать|"
    "пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    "двадцать|тридцать|сорок|пятьдесят|писят|шестьдесят|семьдесят|восемьдесят|"
    "девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|"
    "восемьсот|девятьсот|тысяча|тысячи|тысяч|тысячу|тысячей|"
    "миллион|миллиона|миллионов|миллиону|миллионом|миллиар|миллиард|"
    "миллиарда|миллиардов|лям|ляма|лямов|полтора|полторы|полутора|"
    "сотня|сотни|сотен"
)
_WORD_TOKEN = rf"(?:{_NUMBER_WORDS})"
# Например: «два миллиона триста тысяч», «шесть сотен», «двадцать пять».
_WORD_NUMBER = rf"{_WORD_TOKEN}(?:[ -]*(?:и[ -]*)?{_WORD_TOKEN}){{0,7}}"
_NUMBER = rf"(?:{_DIGITS}|{_WORD_NUMBER})"

# Частые обозначения валют и разрядов. Список широкий: смысловая фильтрация
# будет выполняться на следующем этапе.
_SUFFIX_TOKEN = (
    r"(?:тыс(?:\.?|яч(?:а|и|у|ей|ью)?)?|тыщ(?:а|и|ей)?|"
    r"т\.?\s*р\.?|т(?:ыс\.?)?|"
    r"млн\.?|мл\.?|м\.?|мил(?:лион(?:а|ов|у|ом)?)?|"
    r"млрд\.?|миллиард(?:а|ов|у|ом)?|лям(?:а|ов)?|"
    r"кк|-ку|ку|к|руб(?:\.?|л(?:ь|я|ей|ями|ям)?)?|"
    r"\.?р\.?|рэ|₽|нал(?:\.?|ичными)?|"
    r"дирхам(?:а|ов)?|драм(?:а|ов)?|доллар(?:а|ов)?|\$|евро|€)"
)
_AMOUNT_SUFFIX = rf"(?:\s*{_SUFFIX_TOKEN}(?![\w])){{0,2}}"

# Единицы могут уточнять цену за объём, время или площадь. Не захватываем
# следующие за суммой произвольные слова.
_RATE_SUFFIX = (
    r"(?:\s*(?:за|в|/\s*)\s*"
    r"(?:куб(?:\.?|ометр(?:а|ов)?)?|час(?:а|ов)?|мес(?:\.?|яц(?:а|ев)?)?|"
    r"сут(?:ки|ок)?|день|смен(?:у|а)|штуку|шт\.?|кг|грамм(?:а|ов)?|"
    r"м(?:\s*[²2])?|кв\.?\s*м|сотку|этаж|рейс|комплект))?"
)

# Сначала стараемся захватить диапазон целиком. Поддерживаются дефисы,
# тире и запись через слово «до».
_RANGE_SEP = r"(?:\s*(?:[-–—]|\bдо\b)\s*)"
_CANDIDATE_RE = re.compile(
    rf"(?<![\w])(?P<amount>{_NUMBER})"
    rf"(?P<range>{_RANGE_SEP}{_NUMBER})?"
    rf"(?P<suffix>{_AMOUNT_SUFFIX})"
    rf"(?P<rate>{_RATE_SUFFIX})"
    rf"(?![\w])",
    flags=re.IGNORECASE | re.UNICODE,
)
# В чатах иногда пропускают пробел: «2000заберу», «3.1отдадите». Для чисел
# добавляем запасной поиск без пробела перед следующим словом.
_DIGIT_INLINE_RE = re.compile(
    rf"(?<![\\w])(?P<amount>{_DIGITS})"
    rf"(?!\\d)",
    flags=re.IGNORECASE | re.UNICODE,
)
_PREFIX_AMOUNT_RE = re.compile(
    rf"(?<![\w])(?P<prefix>млн\.?|мл\.?|мил(?:лион(?:а|ов|у|ом)?)?|"
    rf"лям(?:а|ов)?|тыс(?:\.?|яч(?:а|и|у|ей)?)?|тыщ(?:а|и|ей)?|т\.?\s*р\.?)"
    rf"\s+(?P<amount>{_DIGITS})(?P<suffix>{_AMOUNT_SUFFIX})(?![\w])",
    flags=re.IGNORECASE | re.UNICODE,
)

def find_candidates(text: str) -> list[dict[str, object]]:
    """Находит неперекрывающиеся ценовые кандидаты в тексте.

    Позиции задаются по исходной Python-строке, правая граница не включается.
    ``raw_text`` копируется без изменений. Слова «за» и «максимум» не входят
    во фрагмент, потому что стоят перед суммой.
    """
    if not text:
        return []

    results: list[dict[str, object]] = []
    for match in _CANDIDATE_RE.finditer(text):
        start, end = match.span()
        raw = text[start:end].strip()
        if not raw:
            continue
        # Если правило захватило крайний пробел, поправляем вместе с ним позиции.
        left_trim = len(text[start:end]) - len(text[start:end].lstrip())
        right_trim = len(text[start:end]) - len(text[start:end].rstrip())
        start += left_trim
        end -= right_trim
        raw = text[start:end]
        range_text = match.group("range")
        item: dict[str, object] = {
            "start_char": start,
            "end_char": end,
            "raw_text": raw,
            "candidate_type": "range" if range_text else "amount",
            "range_text": range_text.strip() if range_text else "",
        }
        results.append(item)

    for match in _DIGIT_INLINE_RE.finditer(text):
        start, end = match.span()
        raw = text[start:end].strip()
        if not raw:
            continue
        left_trim = len(text[start:end]) - len(text[start:end].lstrip())
        right_trim = len(text[start:end]) - len(text[start:end].rstrip())
        start += left_trim
        end -= right_trim
        results.append({
            "start_char": start,
            "end_char": end,
            "raw_text": text[start:end],
            "candidate_type": "amount_inline",
            "range_text": "",
        })

    for match in _PREFIX_AMOUNT_RE.finditer(text):
        start, end = match.span()
        raw = text[start:end].strip()
        if not raw:
            continue
        left_trim = len(text[start:end]) - len(text[start:end].lstrip())
        right_trim = len(text[start:end]) - len(text[start:end].rstrip())
        start += left_trim
        end -= right_trim
        results.append({
            "start_char": start,
            "end_char": end,
            "raw_text": text[start:end],
            "candidate_type": "prefix_amount",
            "range_text": "",
        })

    results.sort(key=lambda item: (int(item["start_char"]), int(item["end_char"])))
    # В записи «мил 5» оставляем целый фрагмент, а не отдельную вложенную «5».
    filtered: list[dict[str, object]] = []
    seen_spans: set[tuple[int, int]] = set()
    for item in results:
        span = (int(item["start_char"]), int(item["end_char"]))
        if span in seen_spans:
            continue
        seen_spans.add(span)
        if any(
            int(other["start_char"]) <= int(item["start_char"])
            and int(other["end_char"]) >= int(item["end_char"])
            and (
                other["candidate_type"] in {"prefix_amount", "range"}
                or (
                    int(other["start_char"]) == int(item["start_char"])
                    and int(other["end_char"]) > int(item["end_char"])
                )
            )
            for other in results
            if other is not item
        ):
            continue
        filtered.append(item)
    return filtered


def iter_candidate_rows(csv_path: Path) -> Iterator[dict[str, str | int]]:
    """Читает CSV и возвращает отдельную запись для каждого кандидата."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"chat_id", "vertical", "payload"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В {csv_path} не хватает колонок: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            chat_id = row["chat_id"]
            try:
                messages = json.loads(row["payload"])
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"Некорректный payload в {csv_path}, строка {row_number}") from exc
            if not isinstance(messages, list):
                raise ValueError(f"Поле payload должно быть JSON-массивом: {csv_path}, строка {row_number}")

            for message_idx, message in enumerate(messages):
                if not isinstance(message, dict) or not isinstance(message.get("text"), str):
                    continue
                text = message["text"]
                side = message.get("side")
                speaker = "seller" if side is True else "buyer" if side is False else "unknown"
                for candidate in find_candidates(text):
                    yield {
                        "chat_id": chat_id,
                        "vertical": row["vertical"],
                        "message_idx": message_idx,
                        "side": "true" if side is True else "false" if side is False else "",
                        "speaker": speaker,
                        "start_char": candidate["start_char"],
                        "end_char": candidate["end_char"],
                        "raw_text": candidate["raw_text"],
                        "candidate_type": candidate["candidate_type"],
                        "range_text": candidate["range_text"],
                        "message_text": text,
                    }


def extract_file(input_path: Path, output_path: Path) -> int:
    """Сохраняет кандидатов из одного CSV в UTF-8 и возвращает их число."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "chat_id", "vertical", "message_idx", "side", "speaker",
        "start_char", "end_char", "raw_text", "candidate_type",
        "range_text", "message_text",
    ]
    count = 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for candidate in iter_candidate_rows(input_path):
            writer.writerow(candidate)
            count += 1
    return count


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Найти кандидатов на цену в CSV с чатами Авито")
    parser.add_argument("--input-dir", type=Path, required=True, help="Папка с train.csv, val.csv и test.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/candidates"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args(argv)

    for split in args.splits:
        source = args.input_dir / f"{split}.csv"
        if not source.exists():
            print(f"Файл не найден, пропускаю: {source}", file=sys.stderr)
            continue
        output = args.output_dir / f"{split}_candidates.csv"
        count = extract_file(source, output)
        print(f"{split}: {count:,} candidates -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
