# MLOps-развертывание: MLflow + PostgreSQL + MinIO + FastAPI

разворачивается небольшой MLOps-стек для обучения, хранения и запуска ML-модели

Используются:
- **MLflow** - для трекинга экспериментов и регистрации модели
- **PostgreSQL** - для хранения метаданных MLflow
- **MinIO** - для хранения артефактов модели
- **FastAPI** - для REST API инференса
- **MLServer** - как дополнительный вариант запуска модели

## Структура проекта

```text
mlops-mlflow-seldon/
  .env
  docker-compose.yml
  Dockerfile.api
  Dockerfile.mlflow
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
```

## Что делает проект

1. Поднимает инфраструктуру через Docker Compose
2. Обучает модель на датасете Iris
3. Сохраняет параметры, метрики и модель в MLflow
4. Складывает артефакты модели в MinIO
5. Регистрирует модель в MLflow под именем `IrisClassifier`
6. Загружает модель из MLflow в FastAPI
7. Позволяет получить предсказание через REST API

## Запуск проекта

### 1.Запуск инфраструктуры
```bash
docker compose up -d postgres minio minio-create-bucket mlflow
```

**MLflow UI**: `http://localhost:5000`

### 2. Обучение и регистрация модели


```bash
docker compose --profile tools run --rm trainer
```
После выполнения:
- в MLflow появится эксперимент
- модель зарегистрируется как `IrisClassifier`
- для модели будет назначен alias
```text
models:/IrisClassifier@champion
```

### 3 Запуск FastAPI

```bash
docker compose up -d api
```

Swagger-документация
- `http://localhost:8001/docs`

## Проверка FastAPI
### Проверка состояния сервиса

```bash
curl http://localhost:8001/health
```

Ответ:

```json
{ "status": "ok","model_uri": "models:/IrisClassifier@champion"}
```

### Проверка предсказания
```bash
curl -X POST "http://localhost:8001/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      [5.1, 3.5, 1.4, 0.2],
      [6.7, 3.1, 4.7, 1.5],
      [7.2, 3.6, 6.1, 2.5]
    ]
  }'
```

Ответ:

```json
{ "model_uri": "models:/IrisClassifier@champion", "predictions": [0, 1, 2]}
```

## MLServer
Запуск:

```bash
docker compose --profile mlserver up -d mlserver
```

работа сервера:

```bash
curl http://localhost:8080/v2
curl http://localhost:8080/v2/models/iris-classifier
```

## пееременные окружения

- `MLFLOW_TRACKING_URI` - адрес MLflow Tracking Server
- `AWS_ACCESS_KEY_ID` - логин MinIO
- `AWS_SECRET_ACCESS_KEY` - пароль MinIO
- `MLFLOW_S3_ENDPOINT_URL` - адрес MinIO как S3-хранилища
- `MODEL_URI` - URI модели для FastAPI и MLServer

## хранение где и что

- **метаданные MLflow** - в PostgreSQL
- **артефакты модели** - в MinIO
- **инференс через REST API** - в FastAPI
- **дополнительный запуск модели** - через MLServer

## Логирование
В FastAPI настроено логирование через модуль `logging`
Проверить логи можно так

```bash
docker compose logs -f api
```

## Полезные команды
Остановить все контейнеры

```bash
docker compose down
```
Остановить все контейнеры и удалить volumes
```bash
docker compose down -v
```
Посмотреть логи MLflow
```bash
docker compose logs -f mlflow
```
Посмотреть логи FastAPI

```bash
docker compose logs -f api
```
Посмотреть логи MLServer
```bash
docker compose --profile mlserver logs -f mlserver
```
## Результат

- инфраструктура поднимается через `docker-compose`
- модель обучается и сохраняется в MLflow
- метаданные хранятся в PostgreSQL
- артефакты модели сохраняются в MinIO
- FastAPI загружает модель из MLflow и выдает предсказания
- документация FastAPI доступна через Swagger
- MLServer можно использовать как дополнительный способ запуска модели
