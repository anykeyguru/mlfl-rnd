import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MLFLOW_EXPERIMENT = "exp_iris"
MODEL_NAME="iris_clf"
def get_iris_data():
    raw = load_iris(as_frame=True)
    df = raw.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
            "target": "species",
        }
    )
    df = df.dropna()
    df[FEATURE_COLS] = df[FEATURE_COLS].astype("float32")
    df["species"] = df["species"].astype("int64")
    return df


def next_model_name(experiment_id: str, prefix: str = "model_v") -> str:
    """Смотрит уже залогированные Logged Model в эксперименте и
    возвращает следующее инкрементное имя: model_v1, model_v2, ...
    Номер = (макс. существующий) + 1, устойчиво к пропускам/удалениям."""
    client = MlflowClient()
    existing = client.search_logged_models(experiment_ids=[experiment_id])
    nums = [
        int(m.name[len(prefix):])
        for m in existing
        if m.name and m.name.startswith(prefix) and m.name[len(prefix):].isdigit()
    ]
    return f"{prefix}{(max(nums) + 1) if nums else 1}"


def log_dataframe_artifact(df: pd.DataFrame, filename: str, artifact_path: str):
    """Сохраняет DataFrame в CSV во временную папку и кладёт его
    в артефакты текущего MLflow-рана под нужной подпапкой."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        local_path = Path(tmp_dir) / filename
        df.to_csv(local_path, index=False)
        mlflow.log_artifact(str(local_path), artifact_path=artifact_path)


if __name__ == "__main__":
    training_df = get_iris_data()
    X = training_df[FEATURE_COLS]
    y = training_df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    experiment = mlflow.set_experiment(MLFLOW_EXPERIMENT)

    # Инкрементное имя модели по числу предыдущих обучений в эксперименте.
    model_name = next_model_name(experiment.experiment_id)
    print(f"[train] logging model as '{model_name}'")

    params = {"n_estimators": 200, "max_depth": 4, "random_state": 42}
    with mlflow.start_run() as run:
        tags = {
            "engineering": "ML platform",
            "release.candidate": "RC1",
            "release.version": "2.0"
        }
        # set tags
        mlflow.set_tags(tags)

        # --- Шаг 1: сохраняем ПОЛНЫЙ датасет в артефакты ---
        # Полная, уже подготовленная (чистая) выборка целиком — так можно
        # воспроизвести любой сплит и проверить исходные данные рана.
        log_dataframe_artifact(training_df, "iris_full.csv", artifact_path="data")
        mlflow.log_param("dataset_rows", len(training_df))

        # --- Шаг 2: сохраняем train/test выборки в артефакты ---
        # Кладём features + target вместе, чтобы каждый файл был
        # самодостаточным для повторного обучения/валидации.
        train_df = X_train.assign(species=y_train)
        test_df = X_test.assign(species=y_test)
        log_dataframe_artifact(train_df, "iris_train.csv", artifact_path="data/split")
        log_dataframe_artifact(test_df, "iris_test.csv", artifact_path="data/split")
        mlflow.log_params(
            {"train_rows": len(train_df), "test_rows": len(test_df), "test_size": 0.25}
        )

        # --- Шаг 3: обучение модели ---
        clf = RandomForestClassifier(**params)
        clf.fit(X_train, y_train)

        # --- Шаг 4: оценка качества на тесте ---
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        print(f"[train] accuracy={acc:.3f} f1_macro={f1:.3f}")

        # --- Шаг 5: логируем параметры и метрики ---
        mlflow.log_params(params)
        mlflow.log_metrics({"accuracy": acc, "f1_macro": f1})

        # --- Шаг 6: логируем и регистрируем саму модель ---
        # Выход приводим к float64: метки класса int64 иначе дают warning
        # про невозможность хранить пропуски в int-колонках схемы.
        signature = infer_signature(X_test, preds.astype("float64"))
        model_info = mlflow.sklearn.log_model(
            clf,
            name=model_name,
            signature=signature,
            input_example=X_test.head(3),
            registered_model_name=MODEL_NAME,
        )
        # Отдельно log_model_params не вызываем: параметры рана
        # (Шаг 5) MLflow 3.x автоматически привязывает к Logged Model,
        # повторная запись тех же ключей = UNIQUE constraint error.
        print(f"[model] id={model_info.model_id} params={model_info.params}")

        run_id = run.info.run_id
        mlflow.set_tag("run_id", run_id)

        run = mlflow.last_active_run()
        print("Active run_id: {}".format(run.info.run_id))