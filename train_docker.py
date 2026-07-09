"""
Training script for the Docker Compose stack.
MLflow  → http://localhost:5001
MinIO   → http://localhost:9000  (S3-compatible artifact store)
"""
import os
import warnings
import argparse
import logging

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import requests
import mlflow
import mlflow.sklearn

# Point at the local Docker Compose stack
MLFLOW_URL = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
TRAINER_USER = os.environ.get("MLFLOW_TRACKING_USERNAME", "trainer")
TRAINER_PASS = os.environ.get("MLFLOW_TRACKING_PASSWORD", "TrainerPass456!")
ADMIN_USER = os.environ.get("MLFLOW_ADMIN_USERNAME", "admin")
ADMIN_PASS = os.environ.get("MLFLOW_ADMIN_PASSWORD", "Changeme123!")

os.environ.setdefault("MLFLOW_TRACKING_URI", MLFLOW_URL)
os.environ.setdefault("MLFLOW_TRACKING_USERNAME", TRAINER_USER)
os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", TRAINER_PASS)
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "minioadmin")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minioadmin")


def _grant(resource_type: str, resource_id: str, username: str, permission: str):
    """Grant permission idempotently (admin call, swallows RESOURCE_ALREADY_EXISTS)."""
    resp = requests.post(
        f"{MLFLOW_URL}/api/3.0/mlflow/users/permissions/grant",
        json={"username": username, "resource_type": resource_type,
              "resource_id": resource_id, "permission": permission},
        auth=(ADMIN_USER, ADMIN_PASS),
        timeout=10,
    )
    body = resp.json() if resp.content else {}
    if body.get("error_code") == "RESOURCE_ALREADY_EXISTS":
        return
    if resp.status_code != 200:
        logger.warning("grant %s %s on %s/%s failed: %s",
                       permission, username, resource_type, resource_id, resp.text)


def ensure_permissions(experiment_id: str, model_name: str, username: str):
    _grant("experiment", experiment_id, username, "EDIT")
    _grant("registered_model", model_name, username, "EDIT")

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, default=0.7)
parser.add_argument("--l1_ratio", type=float, default=0.7)
args = parser.parse_args()


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    data = pd.read_csv("data/red-wine-quality.csv")
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment = mlflow.set_experiment("wine-quality-docker")
    ensure_permissions(experiment.experiment_id, "wine-quality-elasticnet", TRAINER_USER)

    with mlflow.start_run(experiment_id=experiment.experiment_id):
        lr = ElasticNet(alpha=args.alpha, l1_ratio=args.l1_ratio, random_state=42)
        lr.fit(train_x, train_y)
        predicted = lr.predict(test_x)

        rmse, mae, r2 = eval_metrics(test_y, predicted)
        print(f"ElasticNet (alpha={args.alpha}, l1_ratio={args.l1_ratio})")
        print(f"  RMSE: {rmse:.4f}  MAE: {mae:.4f}  R2: {r2:.4f}")

        mlflow.log_params({"alpha": args.alpha, "l1_ratio": args.l1_ratio})
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
        mlflow.sklearn.log_model(
            lr,
            name="model",
            registered_model_name="wine-quality-elasticnet",
        )

        run_id = mlflow.active_run().info.run_id
        print(f"\nRun ID : {run_id}")
        print(f"MLflow : http://localhost:5001/#/experiments/{experiment.experiment_id}/runs/{run_id}")
        print(f"MinIO  : http://localhost:9001/browser/mlflow-artifacts")
