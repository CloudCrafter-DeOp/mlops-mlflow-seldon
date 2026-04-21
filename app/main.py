import logging
import os
from contextlib import asynccontextmanager
from typing import Any, List

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
MODEL_URI = os.getenv("MODEL_URI", "models:/IrisClassifier/latest")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("inference-api")

model: Any = None


class PredictRequest(BaseModel):
    data: List[List[float]] = Field(
        ...,
        description="2D array with rows of iris features: sepal length, sepal width, petal length, petal width",
        examples=[[[5.1, 3.5, 1.4, 0.2], [6.7, 3.1, 4.7, 1.5]]],
    )


class PredictResponse(BaseModel):
    model_uri: str
    predictions: List[int]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    logger.info("Loading model from MLflow URI: %s", MODEL_URI)
    model = mlflow.pyfunc.load_model(MODEL_URI)
    logger.info("Model loaded successfully")
    yield


app = FastAPI(
    title="MLflow FastAPI Inference Service",
    version="1.0.0",
    description="REST service that loads an MLflow model and serves predictions.",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info("Incoming request: %s %s", request.method, request.url.path)
    response = await call_next(request)
    logger.info("Completed request: %s %s -> %s", request.method, request.url.path, response.status_code)
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Validation error on %s: %s | body=%s", request.url.path, exc.errors(), exc.body)
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"detail": exc.errors(), "body": exc.body}),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    global model
    if model is None:
        logger.error("Prediction requested before model was loaded")
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    if not payload.data:
        raise HTTPException(status_code=400, detail="Field 'data' must contain at least one row")

    try:
        frame = pd.DataFrame(
            payload.data,
            columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        )
        predictions = model.predict(frame).tolist()
        logger.info("Inference completed for %s rows", len(payload.data))
        return PredictResponse(model_uri=MODEL_URI, predictions=[int(x) for x in predictions])
    except Exception as exc:  # pragma: no cover
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
