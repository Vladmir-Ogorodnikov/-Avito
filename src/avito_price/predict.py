"""Генерация answer.csv для test.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avito_price.train import read_dialogues
from avito_price.modeling import make_candidates, vectorize_documents


def predict_dialogue(
    dialogue: dict[str, Any],
    vectorizers: Any,
    classifier: Any,
    threshold: float,
) -> str:
    """Возвращает лучший фрагмент или NONE."""
    candidates = make_candidates(dialogue["chat_id"], dialogue["vertical"], dialogue["messages"])
    if not candidates:
        return "NONE"

    documents = [candidate.as_document() for candidate in candidates]
    matrix = vectorize_documents(vectorizers, documents)
    scores = classifier.predict_proba(matrix)[:, 1]
    best_idx = int(np.argmax(scores))
    if float(scores[best_idx]) < threshold:
        return "NONE"
    return candidates[best_idx].raw_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Сделать предсказания для test.csv")
    parser.add_argument("--test", type=Path, required=True, help="Путь к test.csv")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model/price_ranker.joblib"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    dialogues = read_dialogues(args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["chat_id", "target_price"], quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for dialogue in dialogues:
            threshold = float(bundle["thresholds"].get(dialogue["vertical"], 1.01))
            prediction = predict_dialogue(
                dialogue,
                bundle["vectorizers"],
                bundle["classifier"],
                threshold,
            )
            writer.writerow({"chat_id": dialogue["chat_id"], "target_price": prediction})

    print(f"Создан файл: {args.output} ({len(dialogues):,} строк)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
