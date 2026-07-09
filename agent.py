import os
import requests
import mlflow

mlflow.set_tracking_uri("http://localhost:5001")
# LoggedModel-артефакты (log_model_params и т.п.) грузятся клиентом напрямую в MinIO (S3),
# в обход mlflow-сервера — эндпоинт и ключи нужны и здесь.
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "minioadmin")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minioadmin")

MLFLOW_GATEWAY_URL = "http://localhost:5001/gateway/mlflow/v1/chat/completions"
GATEWAY_ENDPOINT_NAME = "own_endp"  # ваш gateway-эндпоинт (Anthropic под капотом)

mlflow.set_experiment(experiment_id="7")

# Define a new GenAI app version, represented as an MLflow LoggedModel
mlflow.set_active_model(name="my-app-v1")

# Log LLM hyperparameters, prompts, and more.
# log_model_params делает INSERT, а не UPSERT — при повторном запуске set_active_model
# находит тот же LoggedModel "my-app-v1", и повторная вставка тех же ключей падает
# на unique-constraint. Параметры версии модели логичны только один раз, поэтому
# дубликат просто пропускаем.
try:
    mlflow.log_model_params({
        "prompt_template": "My prompt template",
        "llm": GATEWAY_ENDPOINT_NAME,
        "temperature": 0.2,
    })
except mlflow.exceptions.MlflowException as e:
    if "UniqueViolation" in str(e) or "already exists" in str(e):
        print("Параметры для этой версии модели уже залогированы — пропускаю.")
    else:
        raise


# Define application code and add MLflow tracing to capture requests and responses.
@mlflow.trace
def predict(query):
    response = requests.post(
        MLFLOW_GATEWAY_URL,
        json={
            "model": GATEWAY_ENDPOINT_NAME,
            "messages": [{"role": "user", "content": query}],
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# Run your application code. Resulting traces are automatically linked to
# your GenAI app version.
if __name__ == "__main__":
    print(predict("What is MLflow?"))
