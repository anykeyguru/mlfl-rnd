.PHONY: ui init up down up-auth down-auth up-webui down-webui up-proxy down-proxy
ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --port 5001

# Чистый инстанс без авторизации (для обучения): сносит volumes и поднимает с нуля.
init:
	docker compose -f docker-compose.yml down -v
	docker compose -f docker-compose.yml up -d --build

up:
	docker compose -f docker-compose.yml up -d

down:
	docker compose -f docker-compose.yml down

# Вариант с basic-auth/RBAC (admin/Changeme123!), см. docker/mlflow/basic_auth.ini
up-auth:
	docker compose -f docker-compose.auth.yml up -d --build

down-auth:
	docker compose -f docker-compose.auth.yml down -v

# Open WebUI (http://localhost:3000), данные персистентны в volume open_webui_data
up-webui:
	docker compose -f docker-compose.webui.yml up -d

down-webui:
	docker compose -f docker-compose.webui.yml down

# Трейс-прокси между Open WebUI и mlflow gateway — привязывает трафик к версии
# приложения (LoggedModel) через mlflow.set_active_model()+@mlflow.trace.
up-proxy:
	docker compose -f docker-compose.proxy.yml up -d --build

down-proxy:
	docker compose -f docker-compose.proxy.yml down