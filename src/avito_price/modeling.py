"""Подготовка примеров и простая модель выбора ценового фрагмента."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer

from avito_price.extract import find_candidates


# Берём токены вместе с пунктуацией, чтобы границы фрагментов совпадали с текстом.
_TOKEN_RE = re.compile(r"\S+")
# Внутри диапазона нужно уметь отдельно рассмотреть обе границы: 45–50 -> 45, 50.
_DIGIT_RE = re.compile(r"\d+(?:[.,’']\d+)*")
_NEGATIVE_RE = re.compile(
    r"не готов|не готова|не готово|не могу|не потяну|не подходит|не устраивает|"
    r"не интерес|неинтерес|дорого|мало|откажусь|не буду",
    re.IGNORECASE,
)
_ACCEPT_RE = re.compile(
    r"готов|могу|предлагаю|предложу|предлагает|бюджет|максимум|в пределах|"
    r"заберу|куплю|приобрел|приобрету|возьму|ближе к|не более|не больше",
    re.IGNORECASE,
)
_DIMENSION_RE = re.compile(
    r"\d\s*[xх×]\s*\d|размер|ширин|высот|площад|соток|см\b|мм\b|м²|кв\.? м|"
    r"гб\b|л\.?с\.?\b|пробег|\b20\d{2}\s*г",
    re.IGNORECASE,
)
@dataclass(frozen=True)
class PriceCandidate:
    """Один возможный ответ с контекстом исходного сообщения."""

    chat_id: str
    vertical: str
    message_idx: int
    start_char: int
    end_char: int
    raw_text: str
    message_text: str
    left_context: str
    right_context: str

    def as_document(self) -> str:
        """Текстовые признаки, из которых модель учится выбирать цену."""
        local_text = f"{self.left_context[-55:]} {self.raw_text} {self.right_context[:55]}"
        found_amounts = find_candidates(self.raw_text)
        covered = [False] * len(self.raw_text)
        for amount in found_amounts:
            start = int(amount["start_char"])
            end = int(amount["end_char"])
            for position in range(max(0, start), min(len(covered), end)):
                covered[position] = True
        extra_words = any(
            char.isalpha() and not covered[position]
            for position, char in enumerate(self.raw_text)
        )
        flags = [
            "PRICE_NEGATION" if _NEGATIVE_RE.search(local_text) else "NO_PRICE_NEGATION",
            "PRICE_ACCEPTANCE" if _ACCEPT_RE.search(local_text) else "NO_PRICE_ACCEPTANCE",
            "EXTRA_WORDS_IN_OUTPUT" if extra_words else "CLEAN_PRICE_SPAN",
            "DIMENSION_OR_ATTRIBUTE" if _DIMENSION_RE.search(local_text) else "NO_DIMENSION_HINT",
            "LEADING_PUNCTUATION" if self.raw_text[:1] in ",;:!?" else "CLEAN_START",
        ]
        return (
            f"VERTICAL {self.vertical} CANDIDATE {self.raw_text} "
            f"LEFT {self.left_context[-55:]} RIGHT {self.right_context[:55]} "
            f"{' '.join(flags)}"
        )


def _token_indexes(tokens: list[re.Match[str]], start: int, end: int) -> tuple[int, int] | None:
    """Находит первый и последний токены, пересекающиеся с отрезком."""
    indexes = [i for i, token in enumerate(tokens) if token.start() < end and token.end() > start]
    if not indexes:
        return None
    return indexes[0], indexes[-1]


def _add_span(spans: set[tuple[int, int]], start: int, end: int, text_length: int) -> None:
    """Добавляет только короткие непустые отрезки."""
    if 0 <= start < end <= text_length and end - start <= 100:
        spans.add((start, end))


def _add_token_span(spans: set[tuple[int, int]], text: str, start: int, end: int) -> None:
    """Добавляет вариант от токенов и ещё вариант без внешней пунктуации."""
    _add_span(spans, start, end, len(text))
    left = start
    right = end
    while left < right and text[left] in "([{«\\\"'":
        left += 1
    while right > left and text[right - 1] in ".,!?;:)]}»\\\"'":
        right -= 1
    _add_span(spans, left, right, len(text))


def _candidate_spans(text: str) -> list[tuple[int, int]]:
    """Создаёт варианты фрагментов вокруг найденных сумм.

    Кроме целой суммы делаем несколько коротких вариантов с соседними словами.
    Это нужно, чтобы модель могла выбрать верхнюю границу диапазона или сумму
    вместе с единицей измерения.
    """
    spans: set[tuple[int, int]] = set()
    tokens = list(_TOKEN_RE.finditer(text))
    base_candidates = find_candidates(text)

    for base in base_candidates:
        base_start = int(base["start_char"])
        base_end = int(base["end_char"])
        _add_span(spans, base_start, base_end, len(text))

        base_tokens = _token_indexes(tokens, base_start, base_end)
        if base_tokens is None:
            continue
        _, last_token = base_tokens

        # Начинаем варианты с каждого числа внутри базового совпадения.
        cores = [(base_start, base_end)]
        for number in _DIGIT_RE.finditer(text, base_start, base_end):
            cores.append((number.start(), number.end()))

        for core_start, core_end in cores:
            core_tokens = _token_indexes(tokens, core_start, core_end)
            if core_tokens is None:
                continue
            core_first, core_last = core_tokens

            # Варианты от числа до нескольких следующих слов.
            for end_token in range(core_last, min(last_token + 2, len(tokens) - 1) + 1):
                _add_token_span(spans, text, core_start, tokens[end_token].end())

            # Короткий контекст до числа и после него тоже может быть частью цены.
            for start_token in range(max(0, core_first - 2), core_first + 1):
                for end_token in range(core_last, min(last_token + 2, len(tokens) - 1) + 1):
                    if end_token - start_token > 7:
                        continue
                    _add_token_span(spans, text, tokens[start_token].start(), tokens[end_token].end())

    return sorted(spans)


def make_candidates(chat_id: str, vertical: str, messages: list[dict[str, Any]]) -> list[PriceCandidate]:
    """Извлекает варианты цен только из реплик покупателя."""
    result: list[PriceCandidate] = []
    for message_idx, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("side") is not False:
            continue
        text = message.get("text")
        if not isinstance(text, str) or not text:
            continue

        for start, end in _candidate_spans(text):
            result.append(PriceCandidate(
                chat_id=str(chat_id),
                vertical=vertical,
                message_idx=message_idx,
                start_char=start,
                end_char=end,
                raw_text=text[start:end],
                message_text=text,
                left_context=text[max(0, start - 70):start],
                right_context=text[end:min(len(text), end + 70)],
            ))
    return result


def find_gold_spans(messages: list[dict[str, Any]], target: str) -> set[tuple[int, int, int]]:
    """Возвращает позиции целевой строки в репликах покупателя."""
    if not target or target == "NONE":
        return set()
    matches: set[tuple[int, int, int]] = set()
    for message_idx, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("side") is not False:
            continue
        text = message.get("text", "")
        if not isinstance(text, str):
            continue
        start = 0
        while True:
            found_at = text.find(target, start)
            if found_at < 0:
                break
            matches.add((message_idx, found_at, found_at + len(target)))
            start = found_at + 1
    return matches


def add_gold_candidates(
    chat_id: str,
    vertical: str,
    messages: list[dict[str, Any]],
    candidates: list[PriceCandidate],
    gold_spans: set[tuple[int, int, int]],
) -> list[PriceCandidate]:
    """Добавляет точную целевую строку, если генератор не создал такой отрезок."""
    known = {(candidate.message_idx, candidate.start_char, candidate.end_char) for candidate in candidates}
    result = list(candidates)
    for message_idx, start, end in gold_spans:
        if (message_idx, start, end) in known:
            continue
        text = messages[message_idx]["text"]
        result.append(PriceCandidate(
            chat_id=str(chat_id),
            vertical=vertical,
            message_idx=message_idx,
            start_char=start,
            end_char=end,
            raw_text=text[start:end],
            message_text=text,
            left_context=text[max(0, start - 70):start],
            right_context=text[end:min(len(text), end + 70)],
        ))
    return result


def vectorize_documents(vectorizers: list[HashingVectorizer], documents: list[str]):
    """Преобразует тексты в разреженные признаки без словаря на весь корпус."""
    return hstack([vectorizer.transform(documents) for vectorizer in vectorizers], format="csr")
