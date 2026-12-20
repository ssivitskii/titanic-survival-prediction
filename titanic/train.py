"""Обучение: выбор модели по кросс-валидации, оценка на отложенной выборке, сохранение.

Запуск: uv run python -m titanic.train
"""

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from titanic.data import DATA_HOME, load_titanic
from titanic.model import SEED, build_pipeline, make_candidates

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-home", type=Path, default=DATA_HOME)
    args = parser.parse_args(argv)

    X, y = load_titanic(args.data_home)
    # Отложенная выборка не участвует в выборе модели и нужна только для итоговой оценки.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Данные: {len(X)} пассажиров, обучение {len(X_train)}, отложено {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\nAccuracy на 5-fold CV (только обучающая часть):")
    cv_means = {}
    for name, estimator in make_candidates().items():
        scores = cross_val_score(build_pipeline(estimator), X_train, y_train, cv=cv, scoring="accuracy")
        cv_means[name] = scores.mean()
        print(f"  {name:<20} {scores.mean():.3f} ± {scores.std():.3f}")
    best = max(cv_means, key=cv_means.get)
    print(f"Выбрана модель: {best}")

    model = build_pipeline(make_candidates()[best]).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    majority = y_train.mode()[0]
    print("\nОтложенная выборка:")
    print(f"  accuracy {accuracy_score(y_test, proba >= 0.5):.3f}")
    print(f"  ROC AUC  {roc_auc_score(y_test, proba):.3f}")
    print(f"  baseline {(y_test == majority).mean():.3f} (всегда «{majority}»)")

    # Итоговая модель переобучается на всех данных с теми же настройками.
    final_model = build_pipeline(make_candidates()[best]).fit(X, y)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.model_path)
    print(f"\nМодель сохранена: {args.model_path}")


if __name__ == "__main__":
    main()
