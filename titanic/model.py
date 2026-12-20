"""Признаки и пайплайн модели: на вход подаются сырые строки о пассажирах."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RAW_COLUMNS = ["pclass", "name", "sex", "age", "sibsp", "parch", "fare", "cabin", "embarked"]
NUMERIC = ["pclass", "age", "fare", "sibsp", "parch", "family_size", "is_alone"]
CATEGORICAL = ["sex", "embarked", "title", "deck"]
COMMON_TITLES = ["Mr", "Mrs", "Miss", "Master"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Строит признаки из сырых колонок; пропуски заполняются позже в пайплайне."""
    title = df["name"].astype(object).str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    title = title.where(title.isin(COMMON_TITLES), "Rare")
    family_size = df["sibsp"] + df["parch"] + 1
    return pd.DataFrame(
        {
            "pclass": df["pclass"].astype(float),
            "age": df["age"].astype(float),
            "fare": df["fare"].astype(float),
            "sibsp": df["sibsp"].astype(float),
            "parch": df["parch"].astype(float),
            "family_size": family_size.astype(float),
            "is_alone": (family_size == 1).astype(float),
            "sex": df["sex"].astype(object),
            "embarked": df["embarked"].astype(object),
            "title": title.astype(object),
            "deck": df["cabin"].astype(object).str[0].fillna("U"),
        },
        index=df.index,
    )


def make_candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED),
    }


def build_pipeline(estimator) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(engineer_features)),
            ("preprocess", preprocess),
            ("model", estimator),
        ]
    )
