# Titanic Survival Prediction

[![tests](https://github.com/ssivitskii/titanic-survival-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ssivitskii/titanic-survival-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-f7931e)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Модель оценивает вероятность того, что пассажир «Титаника» выжил. Она учитывает класс билета, пол, возраст, родственников на борту, тариф, каюту и порт посадки. Модель выбирается честно: кросс-валидацией на обучающей части. Отложенная выборка нужна только для итоговой оценки.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/survival-dark.svg">
  <img src="docs/img/survival-light.svg" width="100%" alt="Доля выживших: 1 класс — женщины 97%, мужчины 34%; 2 класс — 89% и 15%; 3 класс — 49% и 15%">
</picture>

<p align="center">
  <a href="#результаты">Результаты</a> &nbsp;·&nbsp;
  <a href="#как-это-работает">Как это работает</a> &nbsp;·&nbsp;
  <a href="#быстрый-старт">Быстрый старт</a> &nbsp;·&nbsp;
  <a href="#ограничения">Ограничения</a>
</p>

## Результаты

| Отложенная выборка, 262 пассажира | Значение |
|---|---:|
| Accuracy | **0.847** |
| ROC AUC | **0.897** |
| Бейзлайн «никто не выжил» | 0.618 |

Модель выбиралась по 5-fold CV на 1047 пассажирах; отложенные 20% в этом не участвовали. Лучший результат показал случайный лес, но логистическая регрессия отстаёт от него меньше, чем метрика колеблется между фолдами. По сути это ничья.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cv-dark.svg">
  <img src="docs/img/cv-light.svg" width="100%" alt="Accuracy на 5-fold CV: случайный лес 0.805 ± 0.005, логистическая регрессия 0.800 ± 0.010, градиентный бустинг 0.783 ± 0.006">
</picture>

## Как это работает

```mermaid
flowchart LR
    A["OpenML Titanic<br/>1309 пассажиров"] --> B["Удаление<br/>boat, body"]
    B --> C["Стратифицированно<br/>80% / 20%"]
    C -->|80%| D["5-fold CV:<br/>выбор из 3 моделей"]
    D --> E["Оценка на<br/>отложенных 20%"]
    C -->|20%| E
    E --> F["Переобучение<br/>на всех данных"]
    F --> G["models/model.joblib"]
```

**Данные.** [OpenML Titanic, id 40945](https://www.openml.org/d/40945): 1309 пассажиров, выжили 38,2%. При первом запуске датасет скачивается через `sklearn.datasets.fetch_openml` и кэшируется в `data/`; в репозиторий он не входит. Колонки `boat` (номер шлюпки) и `body` (номер найденного тела) известны только после катастрофы и почти прямо выдают ответ, поэтому они удалены.

**Признаки.** Из сырых колонок строятся:

- титул из имени: Mr, Mrs, Miss, Master или Rare;
- палуба по первой букве каюты (U, если каюта неизвестна);
- размер семьи и признак «путешествует один»;
- класс, пол, возраст, тариф и порт посадки как есть.

Пропуски заполняются медианой или самым частым значением. Вся обработка живёт внутри sklearn-пайплайна, поэтому сохранённая модель принимает сырые строки.

**Модели.** Логистическая регрессия, случайный лес и `HistGradientBoostingClassifier`.

## Быстрый старт

Нужен [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ssivitskii/titanic-survival-prediction.git
cd titanic-survival-prediction
uv sync
uv run python -m titanic.train
```

Обучение занимает около 10 секунд. Скрипт печатает CV-таблицу и метрики на отложенной выборке и сохраняет модель в `models/model.joblib`.

**Предсказание.** На вход подаётся CSV с колонками `pclass,name,sex,age,sibsp,parch,fare,cabin,embarked`; пропуски допустимы. Читать можно из файла или из stdin (`-`):

```bash
uv run python -m titanic.predict examples/passengers.csv
```

```
pclass,name,sex,age,sibsp,parch,fare,cabin,embarked,survival_proba,survived
1,"Smith, Mrs. Anna",female,34.0,1,0,80.0,C85,C,0.994,1
3,"Brown, Mr. John",male,22.0,0,0,7.25,,S,0.068,0
2,"Green, Master. Tom",male,4.0,1,1,26.0,,S,0.846,1
3,"White, Miss. Mary",female,,0,0,,,Q,0.633,1
```

Результат пишется в stdout или в файл, если передан `-o result.csv`.

**Тесты.** Тесты не требуют сети: они проверяют признаки, пропуски и CLI на синтетических данных.

```bash
uv run pytest
```

## Структура

```
titanic/
  data.py      загрузка OpenML и удаление утечек
  model.py     признаки, пайплайн, кандидаты
  train.py     CV-отбор, оценка на отложенной выборке, сохранение
  predict.py   CLI для предсказаний по CSV
tests/         тесты без сети
examples/      пример входного CSV
docs/img/      графики для README
```

## Ограничения

- Отложенная выборка небольшая: стандартная ошибка accuracy на ней около ±0.02.
- Случайный лес и логистическая регрессия на CV статистически не различимы.
- Сохранённая модель переобучена на всех 1309 пассажирах, поэтому метрики выше относятся к модели, обученной на 80%.
- Для сабмита на Kaggle модель не подходит: OpenML-версия содержит и пассажиров из тестовой выборки Kaggle вместе с ответами.

## Лицензия

Код распространяется под лицензией [MIT](LICENSE). Данные принадлежат [OpenML](https://www.openml.org/d/40945) и в репозиторий не включены.
