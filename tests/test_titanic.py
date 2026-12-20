import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from titanic.model import build_pipeline, engineer_features, make_candidates

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "passengers.csv"


def synthetic_passengers(n: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    sex = rng.choice(["male", "female"], n)
    titles = np.where(sex == "male", "Mr", "Mrs")
    X = pd.DataFrame(
        {
            "pclass": rng.integers(1, 4, n),
            "name": [f"Doe, {title}. Person{i}" for i, title in enumerate(titles)],
            "sex": sex,
            "age": rng.uniform(1, 70, n),
            "sibsp": rng.integers(0, 3, n),
            "parch": rng.integers(0, 3, n),
            "fare": rng.uniform(5, 100, n),
            "cabin": rng.choice(["C85", "E46", None], n),
            "embarked": rng.choice(["S", "C", "Q"], n),
        }
    )
    return X, pd.Series((sex == "female").astype(int), name="survived")


def test_engineer_features_extracts_title_deck_and_family():
    raw = pd.DataFrame(
        {
            "pclass": [1, 3, 2],
            "name": ["Smith, Mlle. Anna", "Brown, Mr. John", "Green, Rev. Tom"],
            "sex": ["female", "male", "male"],
            "age": [24.0, np.nan, 50.0],
            "sibsp": [1, 0, 0],
            "parch": [2, 0, 0],
            "fare": [80.0, 7.25, 13.0],
            "cabin": ["C85", np.nan, "E46"],
            "embarked": ["C", "S", np.nan],
        }
    )
    features = engineer_features(raw)
    assert features["title"].tolist() == ["Miss", "Mr", "Rare"]
    assert features["deck"].tolist() == ["C", "U", "E"]
    assert features["family_size"].tolist() == [4, 1, 1]
    assert features["is_alone"].tolist() == [0, 1, 1]


@pytest.mark.parametrize("name", list(make_candidates()))
def test_pipeline_predicts_rows_with_missing_values(name):
    X, y = synthetic_passengers()
    model = build_pipeline(make_candidates()[name]).fit(X, y)
    incomplete = X.head(2).copy()
    incomplete.loc[:, ["age", "fare", "cabin", "embarked"]] = np.nan
    proba = model.predict_proba(incomplete)[:, 1]
    assert proba.shape == (2,) and np.all((proba >= 0) & (proba <= 1))


def run_predict(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "titanic.predict", *args],
        cwd=ROOT, input=stdin, capture_output=True, text=True, timeout=60,
    )


@pytest.fixture
def model_path(tmp_path):
    X, y = synthetic_passengers()
    path = tmp_path / "model.joblib"
    joblib.dump(build_pipeline(make_candidates()["logistic_regression"]).fit(X, y), path)
    return path


def test_predict_cli_writes_predictions(model_path):
    result = run_predict(str(EXAMPLE), "--model", str(model_path))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0].endswith("survival_proba,survived")
    assert len(lines) == 1 + len(pd.read_csv(EXAMPLE))


def test_predict_cli_reports_empty_stdin_and_missing_columns(model_path):
    empty = run_predict("-", "--model", str(model_path), stdin="")
    assert empty.returncode == 2 and "не удалось прочитать" in empty.stderr
    partial = run_predict("-", "--model", str(model_path), stdin="pclass,sex\n1,female\n")
    assert partial.returncode == 2 and "нет колонок" in partial.stderr
