"""Обучение модели и подбор порога на отложенной выборке."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from avito_price.modeling import (
    add_gold_candidates,
    find_gold_spans,
    make_candidates,
    vectorize_documents,
)


def read_dialogues(path: Path) -> list[dict[str, Any]]:
    """Читает CSV и декодирует поле payload."""
    dialogues: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"chat_id", "vertical", "payload"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В {path} не хватает колонок: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                messages = json.loads(row["payload"])
            except json.JSONDecodeError as error:
                raise ValueError(f"Некорректный payload в {path}, строка {line_number}") from error
            dialogues.append({
                "chat_id": str(row["chat_id"]),
                "vertical": row["vertical"],
                "messages": messages,
                "target": row.get("target", ""),
            })
    return dialogues


def make_training_rows(dialogues: list[dict[str, Any]]) -> tuple[list[str], list[int], int, int]:
    """Готовит тексты и метки для каждой найденной кандидатуры."""
    documents: list[str] = []
    labels: list[int] = []
    positive_chats = 0
    aligned_chats = 0

    for dialogue in dialogues:
        target = dialogue["target"]
        messages = dialogue["messages"]
        candidates = make_candidates(dialogue["chat_id"], dialogue["vertical"], messages)
        gold_spans = find_gold_spans(messages, target)
        if target != "NONE":
            positive_chats += 1
            if gold_spans:
                aligned_chats += 1
        candidates = add_gold_candidates(
            dialogue["chat_id"], dialogue["vertical"], messages, candidates, gold_spans
        )
        for candidate in candidates:
            is_gold = (candidate.message_idx, candidate.start_char, candidate.end_char) in gold_spans
            documents.append(candidate.as_document())
            labels.append(int(is_gold))

    return documents, labels, positive_chats, aligned_chats


def best_candidate_scores(
    dialogues: list[dict[str, Any]], vectorizers: list[HashingVectorizer], classifier: SGDClassifier
) -> dict[str, tuple[str, float]]:
    """Для каждого чата оставляет лучший кандидат и его вероятность."""
    result: dict[str, tuple[str, float]] = {}
    for dialogue in dialogues:
        candidates = make_candidates(dialogue["chat_id"], dialogue["vertical"], dialogue["messages"])
        if not candidates:
            result[dialogue["chat_id"]] = ("NONE", -1.0)
            continue
        docs = [candidate.as_document() for candidate in candidates]
        matrix = vectorize_documents(vectorizers, docs)
        scores = classifier.predict_proba(matrix)[:, 1]
        best_idx = int(np.argmax(scores))
        best = candidates[best_idx]
        result[dialogue["chat_id"]] = (best.raw_text, float(scores[best_idx]))
    return result


def f1_for_vertical(
    dialogues: list[dict[str, Any]],
    best_by_chat: dict[str, tuple[str, float]],
    vertical: str,
    threshold: float,
) -> float:
    """Считает F1 по правилам задания для одной категории."""
    predicted_count = 0
    target_count = 0
    correct_count = 0
    for dialogue in dialogues:
        if dialogue["vertical"] != vertical:
            continue
        target = dialogue["target"]
        candidate, score = best_by_chat.get(dialogue["chat_id"], ("NONE", -1.0))
        prediction = candidate if score >= threshold else "NONE"
        if target != "NONE":
            target_count += 1
        if prediction != "NONE":
            predicted_count += 1
            if prediction == target:
                correct_count += 1
    denominator = predicted_count + target_count
    return 2 * correct_count / denominator if denominator else 0.0


def choose_thresholds(
    dialogues: list[dict[str, Any]], best_by_chat: dict[str, tuple[str, float]]
) -> dict[str, float]:
    """Подбирает отдельный порог, максимизирующий F1 каждой вертикали."""
    thresholds: dict[str, float] = {}
    verticals = sorted({dialogue["vertical"] for dialogue in dialogues})
    for vertical in verticals:
        best_threshold = 1.01
        best_f1 = -1.0
        # Небольшой шаг делает подбор быстрым и обычно достаточным.
        for threshold in [i / 100 for i in range(0, 101)] + [1.01]:
            score = f1_for_vertical(dialogues, best_by_chat, vertical, threshold)
            if score > best_f1:
                best_f1 = score
                best_threshold = threshold
        thresholds[vertical] = best_threshold
        print(f"{vertical}: порог {best_threshold:.2f}, val F1 {best_f1:.4f}")
    return thresholds


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучить ранжировщик ценовых кандидатов")
    parser.add_argument("--train", type=Path, required=True, help="Путь к train.csv")
    parser.add_argument("--val", type=Path, required=True, help="Путь к val.csv для подбора порога")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    args = parser.parse_args()

    train_rows = read_dialogues(args.train)
    val_rows = read_dialogues(args.val)
    documents, labels, positive_chats, aligned_chats = make_training_rows(train_rows)
    positive_candidates = sum(labels)
    print(f"Диалогов для обучения: {len(train_rows):,}")
    print(f"Примеров-кандидатов: {len(labels):,}; положительных: {positive_candidates:,}")
    print(f"Размеченная цена найдена в сообщении покупателя: {aligned_chats}/{positive_chats}")

    if not positive_candidates:
        raise ValueError("Не найдено ни одного положительного примера. Проверьте извлечение и target.")

    # Эти преобразователи не строят словарь по всему корпусу, поэтому обучение
    # не требует много памяти даже на обычном ноутбуке.
    vectorizers = [
        HashingVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            n_features=2**17,
            alternate_sign=False,
            norm="l2",
            dtype=np.float32,
        ),
        HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            n_features=2**18,
            alternate_sign=False,
            norm="l2",
            dtype=np.float32,
        ),
    ]
    positive_weight = min(25.0, (len(labels) - positive_candidates) / positive_candidates)
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=2e-5,
        class_weight={0: 1.0, 1: positive_weight},
        random_state=42,
        average=True,
    )

    # Обучаем частями: не создаём огромную матрицу признаков сразу.
    random = np.random.default_rng(42)
    indexes = np.arange(len(documents))
    batch_size = 4096
    first_batch = True
    for epoch in range(4):
        random.shuffle(indexes)
        for start in range(0, len(indexes), batch_size):
            batch_indexes = indexes[start:start + batch_size]
            batch_docs = [documents[i] for i in batch_indexes]
            batch_labels = np.asarray([labels[i] for i in batch_indexes])
            matrix = vectorize_documents(vectorizers, batch_docs)
            if first_batch:
                classifier.partial_fit(matrix, batch_labels, classes=np.asarray([0, 1]))
                first_batch = False
            else:
                classifier.partial_fit(matrix, batch_labels)
        print(f"Эпоха {epoch + 1}/4 завершена")

    print("Считаю оценки на val...")
    best_by_chat = best_candidate_scores(val_rows, vectorizers, classifier)
    thresholds = choose_thresholds(val_rows, best_by_chat)
    macro_f1 = np.mean([
        f1_for_vertical(val_rows, best_by_chat, vertical, thresholds[vertical])
        for vertical in thresholds
    ])
    print(f"Macro-F1 на val: {macro_f1:.4f}")

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / "price_ranker.joblib"
    joblib.dump({
        "vectorizers": vectorizers,
        "classifier": classifier,
        "thresholds": thresholds,
        "verticals": sorted(thresholds),
    }, model_path)
    print(f"Модель сохранена: {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
