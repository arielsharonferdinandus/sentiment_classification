import logging
import os
import secrets

import mlflow
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from .config import load_settings
from .model_service import ModelService
from .schemas import ErrorResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

settings = load_settings()  # gagal jika API_KEY belum di-set


if os.environ.get("MLFLOW_TRACKING_URI"):
    mlflow.set_experiment("sentiment-api")
else:
    mlflow.tracing.disable()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = ModelService(settings.model_path, settings.model_name)  # load joblib sekali saat start
    yield


app = FastAPI(
    title="Amazon Video Games Sentiment API",
    version="1.0.0",
    description=(
        "Klasifikasi sentimen ulasan Video Games (positive / negative).\n\n"
        "Autentikasi: kirim static key pada header **`x-api-key`** (tombol *Authorize* di Swagger)."
    ),
    lifespan=lifespan,
)

api_key_header = APIKeyHeader(name="API_KEY", auto_error=False, description="Static security key")


def verify_api_key(key: str | None = Security(api_key_header)) -> None:
    if not key or not secrets.compare_digest(key.encode(), settings.api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"status": "error", "detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    detail = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"], "type": e["type"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"status": "error", "detail": detail})


@app.get("/health", tags=["meta"], summary="Liveness / model check (tanpa auth)")
def health(request: Request):
    m: ModelService = request.app.state.model
    return {"status": "ok", "model_name": m.model_name, "model_version": m.model_version}


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["inference"],
    summary="Prediksi sentimen satu ulasan",
    dependencies=[Depends(verify_api_key)],
    responses={401: {"model": ErrorResponse, "description": "x-api-key salah / tidak ada"},
               422: {"model": ErrorResponse, "description": "Input tidak valid (mis. text kosong)"}},
)
def predict(payload: PredictRequest, request: Request):
    if len(payload.text) > settings.max_text_chars or len(payload.title) > settings.max_title_chars:
        raise HTTPException(status_code=413, detail="Input terlalu panjang")
    return request.app.state.model.predict(payload.title, payload.text)
