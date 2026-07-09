"""
Меняет персону трейс-прокси (docker/trace-proxy/app.py) без пересборки и рестарта
контейнера: регистрирует новую версию системного промпта в MLflow Prompt Registry
и переключает на неё алиас @production.

Запуск:
    python docker/trace-proxy/apply_promt.py "Твой новый текст промпта"

Прокси подхватит изменение сам в течение ~60 секунд (см. PROMPT_CACHE_TTL_SECONDS
в docker-compose.proxy.yml) — просто напишите в чат Open WebUI ещё раз через минуту.
"""
import argparse

import mlflow
import mlflow.genai as g

MLFLOW_TRACKING_URI = "http://localhost:5001"
PROMPT_NAME = "openwebui-system-prompt"
ALIAS = "production"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("template", help="Новый текст системного промпта")
args = parser.parse_args()

v = g.register_prompt(name=PROMPT_NAME, template=args.template)
g.set_prompt_alias(PROMPT_NAME, alias=ALIAS, version=v.version)

print(f"Готово: версия {v.version} промпта '{PROMPT_NAME}' зарегистрирована и назначена алиасу @{ALIAS}.")
print("Прокси подхватит изменение сам в течение ~60 секунд, без рестарта контейнера.")
