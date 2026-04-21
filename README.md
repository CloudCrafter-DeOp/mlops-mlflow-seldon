# MLOps-развертывание: MLflow + PostgreSQL + MinIO + FastAPI + MLServer

- **MLflow** - трекинг экспериментов и хранение моделей.
- **PostgreSQL** - backend store для метаданных MLflow.
- **MinIO** - S3-совместимое хранилище артефактов.
- **FastAPI** - REST API для инференса.
- **MLServer** - альтернативный сервер инференса для MLflow-модели.

## 1. Структура проекта

```text
mlops-mlflow-seldon/
  .env
  docker-compose.yml
  Dockerfile.api
  Dockerfile.mlserver
  Dockerfile.train
  README.md
  requirements-api.txt
  requirements-mlserver.txt
  requirements-train.txt
  train_model.py
  app/
    main.py
    scripts/
    export_model_for_mlserver.py
  mlserver/
    settings.json
    models/
      iris-classifier/
```

## 2. Основные шаги

1. Поднимаем инфраструктуру через `docker compose`:
   - `postgres` на порту `5432`
   - `minio` на порту `9000`
   - `mlflow` на порту `5000`
2. Обучаем модель `LogisticRegression` на датасете Iris
3. Логируем параметры, метрики и модель в MLflow
4. Сохраняем артефакты модели в **MinIO**
5. Регистрируем модель в MLflow Registry под именем **IrisClassifier**
6. Загружаем модель через `mlflow.pyfunc.load_model()` в FastAPI
7. Можем экспортировать модель для **MLServer** и поднять её в Docker

## 3. Запуск

### 3.1. Запуск инфраструктуры

```bash
docker compose up -d postgres minio minio-create-bucket mlflow
```

UI:

- MLflow: `http://localhost:5000`
- MinIO: `http://localhost:9001`

### 3.2 Обучение и логирование модели

```bash
docker compose --profile tools run --rm trainer
```

После запуска в логах появится:

- `Run ID`
- `Model URI`
- alias `models:/IrisClassifier@latest`

### 3.3 FastAPI

```bash
docker compose up -d api
```

Swagger доступен:
- `http://localhost:8000/docs`

### 3.4 Тест FastAPI curl-ом

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      [5.1, 3.5, 1.4, 0.2],
      [6.7, 3.1, 4.7, 1.5],
      [7.2, 3.6, 6.1, 2.5]
    ]
  }'
```
Пример:

```json
{
  "model_uri": "models:/IrisClassifier/latest",
  "predictions": [0, 1, 2]
}
```

## 4. Запуск MLServer
Перед запуском контейнер:

1. Скачивает модель из MLflow (`models:/IrisClassifier/latest`)
2. Формирует `model-settings.json`
3. Стартует `mlserver` на порту `8080`

запуск

```bash
docker compose --profile mlserver up -d mlserver
```

Проверка метаданных:
```bash
curl http://localhost:8080/v2/models/iris-classifier
```

Запрос на инференс через V2 REST API:
```bash
curl -X POST "http://localhost:8080/v2/models/iris-classifier/infer" \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {
        "name": "predict",
        "shape": [3, 4],
        "datatype": "FP32",
        "data": [
          [5.1, 3.5, 1.4, 0.2],
          [6.7, 3.1, 4.7, 1.5],
          [7.2, 3.6, 6.1, 2.5]
        ]
      }
    ]
  }'
```

## 5. Основные переменные окружения
| Переменная | Назначение |
|---|---|
| `MLFLOW_TRACKING_URI` | URL MLflow tracking server |
| `AWS_ACCESS_KEY_ID` | логин MinIO/S3 |
| `AWS_SECRET_ACCESS_KEY` | пароль MinIO/S3 |
| `MLFLOW_S3_ENDPOINT_URL` | S3 endpoint для MinIO |
| `MODEL_URI` | URI модели для FastAPI и MLServer |

## 6. Где что хранится

- **Метаданные MLflow** в PostgreSQL
- **артефакты модели** в MinIO `mlflow`
- **Сервис инференса** в FastAPI (`/predict`)
- **прод-сервис** в MLServer (`/v2/models/.../infer`)

## 8. Мб пригодится(команды)

Остановить всё:

```bash
docker compose down
```

Остановить всё и удалить volumes:

```bash
docker compose down -v
```

Посмотреть логи API:

```bash
docker compose logs -f api
```

Посмотреть логи MLflow:

```bash
docker compose logs -f mlflow
```

Посмотреть логи MLServer:

```bash
docker compose --profile mlserver logs -f mlserver
```
