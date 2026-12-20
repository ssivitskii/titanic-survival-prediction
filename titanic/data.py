"""Загрузка датасета Titanic (OpenML id 40945, 1309 пассажиров)."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

OPENML_ID = 40945
DATA_HOME = Path(__file__).resolve().parent.parent / "data"
# boat (номер шлюпки) и body (номер найденного тела) известны только после
# катастрофы и почти однозначно выдают ответ; home.dest для модели не нужен.
DROPPED_COLUMNS = ["boat", "body", "home.dest"]


def load_titanic(data_home: Path | str = DATA_HOME) -> tuple[pd.DataFrame, pd.Series]:
    """Скачивает датасет при первом вызове (кэш в data_home) и возвращает X, y."""
    bunch = fetch_openml(data_id=OPENML_ID, as_frame=True, data_home=str(data_home))
    X = bunch.data.drop(columns=DROPPED_COLUMNS)
    y = bunch.target.astype(int).rename("survived")
    return X, y
