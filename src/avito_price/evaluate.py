"""Оценка готовой модели на размеченной выборке."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from avito_price.predict import predict_dialogue
from avito_price.train import read_dialogues


def main() -> int:
    parser = argparse.ArgumentParser(description="Посчитать точный macro-F1 на размеченных данных")
    parser.add_argument("--data", type=Path, required=True, help="Размеченный CSV, например val.csv")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model/price_ranker.joblib"))
    parser.add_argument("--predictions", type=Path, default=Path("artifacts/val_predictions.csv"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    dialogues = read_dialogues(args.data)
    predictions: dict[str, str] = {}
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["chat_id", "vertical", "target", "prediction"])
        writer.writeheader()
        for dialogue in dialogues:
            threshold = float(bundle["thresholds"].get(dialogue["vertical"], 1.01))
            prediction = predict_dialogue(
                dialogue,
                bundle["vectorizers"],
                bundle["classifier"],
                threshold,
            )
            predictions[dialogue["chat_id"]] = prediction
            writer.writerow({
                "chat_id": dialogue["chat_id"],
                "vertical": dialogue["vertical"],
                "target": dialogue["target"],
                "prediction": prediction,
            })

    scores = []
    for vertical in sorted({row["vertical"] for row in dialogues}):
        group = [row for row in dialogues if row["vertical"] == vertical]
        target_count = sum(row["target"] != "NONE" for row in group)
        predicted_count = sum(predictions[row["chat_id"]] != "NONE" for row in group)
        correct_count = sum(predictions[row["chat_id"]] == row["target"] and row["target"] != "NONE" for row in group)
        denominator = predicted_count + target_count
        score = 2 * correct_count / denominator if denominator else 0.0
        scores.append(score)
        print(
            f"{vertical}: F1={score:.4f}, C={correct_count}, "
            f"P={predicted_count}, T={target_count}"
        )
    print(f"Macro-F1: {float(np.mean(scores)):.4f}")
    print(f"Предсказания сохранены: {args.predictions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
