FROM python:3.11-slim

RUN pip install --no-cache-dir "mlflow[auth]==3.14.0" boto3 psycopg2-binary

EXPOSE 5000

ENTRYPOINT ["mlflow"]
