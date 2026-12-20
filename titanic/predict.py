"""Предсказание выживания для пассажиров из CSV.

Запуск: uv run python -m titanic.predict examples/passengers.csv
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from titanic.model import RAW_COLUMNS
from titanic.train import DEFAULT_MODEL_PATH


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="CSV с пассажирами; '-' — читать из stdin")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("-o", "--output", default="-", help="CSV с результатом; по умолчанию stdout")
    args = parser.parse_args(argv)

    if not args.model.exists():
        parser.error(f"модель {args.model} не найдена, сначала запустите python -m titanic.train")
    try:
        passengers = pd.read_csv(sys.stdin if args.input == "-" else args.input)
    except (FileNotFoundError, pd.errors.EmptyDataError) as error:
        parser.error(f"не удалось прочитать {args.input}: {error}")
    missing = [column for column in RAW_COLUMNS if column not in passengers.columns]
    if missing:
        parser.error(f"во входном CSV нет колонок: {', '.join(missing)}")

    model = joblib.load(args.model)
    proba = model.predict_proba(passengers)[:, 1]
    result = passengers.assign(survival_proba=proba.round(3), survived=(proba >= 0.5).astype(int))
    result.to_csv(sys.stdout if args.output == "-" else args.output, index=False)


if __name__ == "__main__":
    main()
