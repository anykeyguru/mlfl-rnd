import json
import os

import httpx
import mlflow
import mlflow.genai
import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_GATEWAY_URL = os.environ.get(
    "MLFLOW_GATEWAY_URL", "http://mlflow:5000/gateway/mlflow/v1/chat/completions"
)
MLFLOW_EXPERIMENT_ID = os.environ.get("MLFLOW_EXPERIMENT_ID", "7")
APP_VERSION_NAME = os.environ.get("APP_VERSION_NAME", "my-app-v2")
GATEWAY_ENDPOINT_NAME = os.environ.get("GATEWAY_ENDPOINT_NAME", "own_endp")

# Промпт версионируется в MLflow Prompt Registry, а не в коде/env прокси.
# Чтобы сменить персону — регистрируете новую версию промпта и двигаете алиас
# @production на неё (mlflow.genai.set_prompt_alias) — прокси подхватит её сам,
# без пересборки образа и редеплоя.
PROMPT_NAME = os.environ.get("PROMPT_NAME", "openwebui-system-prompt")
PROMPT_ALIAS = os.environ.get("PROMPT_ALIAS", "production")
PROMPT_CACHE_TTL_SECONDS = float(os.environ.get("PROMPT_CACHE_TTL_SECONDS", "60"))
DEFAULT_SYSTEM_PROMPT = (
    "Ты — ассистент курса по MLflow (проект mlflow_udemy). Отвечай кратко и по делу, "
    "структурируй ответ, при уместности давай практические примеры кода."
)

# own_endp настроен с extended thinking — этот режим Anthropic не допускает
# параметр temperature вообще, поэтому его не форсируем.
TEMPERATURE = os.environ.get("TEMPERATURE")  # None по умолчанию — не отправляем

os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000"))
os.environ.setdefault("AWS_ACCESS_KEY_ID", os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"))
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
mlflow.set_active_model(name=APP_VERSION_NAME)

PROMPT_URI = f"prompts:/{PROMPT_NAME}@{PROMPT_ALIAS}"

# Бутстрап: если алиас @production ещё ни на что не указывает (первый запуск),
# создаём версию 1 из дефолтного текста и вешаем на неё алиас.
if mlflow.genai.load_prompt(PROMPT_URI, allow_missing=True, link_to_model=False) is None:
    _initial = mlflow.genai.register_prompt(
        name=PROMPT_NAME,
        template=DEFAULT_SYSTEM_PROMPT,
        commit_message="initial version (bootstrap by trace-proxy)",
    )
    mlflow.genai.set_prompt_alias(PROMPT_NAME, alias=PROMPT_ALIAS, version=_initial.version)

_model_params = {"llm": GATEWAY_ENDPOINT_NAME}
if TEMPERATURE is not None:
    _model_params["temperature"] = TEMPERATURE

try:
    mlflow.log_model_params(_model_params)
except mlflow.exceptions.MlflowException as e:
    # log_model_params делает INSERT, а не UPSERT — при рестарте прокси с той же
    # APP_VERSION_NAME он находит тот же LoggedModel и повторная вставка тех же
    # ключей падает на unique-constraint. Дубликат просто пропускаем.
    if "UniqueViolation" not in str(e) and "already exists" not in str(e):
        raise

app = FastAPI()


def get_system_prompt() -> str:
    # cache_ttl_seconds — SDK сам кэширует и не бьёт в сервер на каждый запрос;
    # link_to_model=True привязывает использованную версию промпта к активной
    # модели (my-app-v2) — видно в MLflow UI, какая версия промпта реально работала.
    prompt_version = mlflow.genai.load_prompt(
        PROMPT_URI, cache_ttl_seconds=PROMPT_CACHE_TTL_SECONDS, link_to_model=True
    )
    return prompt_version.template


@mlflow.trace(name="openwebui_chat", span_type="AGENT")
def call_gateway(payload: dict) -> dict:
    gateway_payload, _ = _build_gateway_payload(payload, stream=False)
    response = requests.post(MLFLOW_GATEWAY_URL, json=gateway_payload, timeout=120)
    response.raise_for_status()
    return response.json()


def _build_gateway_payload(payload: dict, *, stream: bool) -> tuple[dict, list]:
    system_prompt = get_system_prompt()
    client_messages = [m for m in payload.get("messages", []) if m.get("role") != "system"]
    messages = [{"role": "system", "content": system_prompt}] + client_messages

    gateway_payload = {
        **payload,
        "model": GATEWAY_ENDPOINT_NAME,
        "messages": messages,
        "stream": stream,
    }
    gateway_payload.pop("temperature", None)  # own_endp (extended thinking) не принимает temperature
    if TEMPERATURE is not None:
        gateway_payload["temperature"] = TEMPERATURE
    return gateway_payload, messages


async def stream_gateway(payload: dict):
    gateway_payload, messages = _build_gateway_payload(payload, stream=True)

    with mlflow.start_span(name="openwebui_chat_stream", span_type="AGENT") as span:
        span.set_inputs({"messages": messages})
        collected = []
        buffer = b""
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", MLFLOW_GATEWAY_URL, json=gateway_payload) as response:
                response.raise_for_status()
                async for raw_chunk in response.aiter_raw():
                    yield raw_chunk  # клиенту — как есть, без переразбора SSE-фреймов
                    buffer += raw_chunk
                    while b"\n\n" in buffer:
                        event, buffer = buffer.split(b"\n\n", 1)
                        text = event.decode("utf-8", "replace").strip()
                        if not text.startswith("data:"):
                            continue
                        data = text[len("data:"):].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            delta = json.loads(data)["choices"][0].get("delta", {})
                            if delta.get("content"):
                                collected.append(delta["content"])
                        except Exception:
                            pass  # best-effort — не должно ломать сам стрим
        span.set_outputs({"content": "".join(collected)})


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    if payload.get("stream"):
        return StreamingResponse(stream_gateway(payload), media_type="text/event-stream")
    result = call_gateway(payload)
    return JSONResponse(result)


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": APP_VERSION_NAME, "object": "model", "owned_by": "mlflow-trace-proxy"}],
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app_version": APP_VERSION_NAME,
        "gateway_endpoint": GATEWAY_ENDPOINT_NAME,
        "prompt_uri": PROMPT_URI,
    }
