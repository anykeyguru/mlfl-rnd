import os
import pandas as pd
import mlflow.pyfunc

# Те же три переменные что и в train_docker.py — клиент читает их автоматически
os.environ.setdefault("MLFLOW_TRACKING_URI",      "http://localhost:5001")
os.environ.setdefault("MLFLOW_TRACKING_USERNAME", "trainer")
os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", "TrainerPass456!")
# Артефакты лежат в MinIO — клиент идёт туда напрямую для скачивания модели
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL",   "http://localhost:9000")
os.environ.setdefault("AWS_ACCESS_KEY_ID",        "minioadmin")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY",    "minioadmin")

# models:/<name>/<version|stage>  — клиент сначала спрашивает сервер где артефакт,
# потом скачивает из S3. Оба шага требуют кред.
model = mlflow.pyfunc.load_model("models:/wine-quality-elasticnet/1")

data = pd.read_csv("data/red-wine-quality.csv").drop(columns=["quality"])
predictions = model.predict(data)
print(predictions[:10])
