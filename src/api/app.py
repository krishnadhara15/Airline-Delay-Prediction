"""Real-time inference: flight JSON in, delay risk score out."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from src.data.preprocess import reshape_for_sequence_models

STATIC_DIR = _ROOT / "static"

app = FastAPI(
    title="Airline Delay Prediction API",
    description="Predict flight delay probability from scheduled flight details",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_estimator: Any = None
_preprocessor: Any = None
_meta: Optional[dict] = None
_model_type: Optional[str] = None


class FlightRequest(BaseModel):
    carrier: str = Field(..., examples=["C03"])
    origin: str = Field(..., examples=["APT12"])
    dest: str = Field(..., examples=["APT05"])
    month: int = Field(..., ge=1, le=12, examples=[5])
    day_of_week: int = Field(..., ge=0, le=6, examples=[2])
    scheduled_dep_hour: int = Field(..., ge=0, le=23, examples=[18])
    scheduled_arr_hour: int = Field(..., ge=0, le=23, examples=[21])
    distance: int = Field(..., ge=50, examples=[1240])
    origin_congestion: float = Field(..., ge=0, le=1, examples=[0.28])
    weather_risk: float = Field(..., ge=0, le=1, examples=[0.42])


class PredictResponse(BaseModel):
    delayed: bool
    delay_probability: float
    risk_level: str
    model: str
    metrics: Optional[dict] = None


def _load_artifacts() -> None:
    global _estimator, _preprocessor, _meta, _model_type
    if not config.META_PATH.exists():
        raise FileNotFoundError("No trained artifacts found. Run: python -m src.model.train")

    _meta = joblib.load(config.META_PATH)
    _model_type = _meta["model_type"]

    if _model_type == "keras":
        from tensorflow import keras

        _estimator = keras.models.load_model(config.MODEL_PATH)
        _preprocessor = joblib.load(config.PIPELINE_PATH)
    else:
        _estimator = joblib.load(config.PIPELINE_PATH)
        _preprocessor = None


def _request_to_frame(req: FlightRequest):
    import pandas as pd

    return pd.DataFrame([req.model_dump()])


@app.get("/")
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(404, "UI not found. Expected static/index.html")
    return FileResponse(index_path)


@app.on_event("startup")
def startup() -> None:
    try:
        _load_artifacts()
    except FileNotFoundError:
        pass


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _estimator is not None, "model": (_meta or {}).get("model_name")}


@app.get("/metrics")
def metrics() -> dict:
    if _meta is None:
        raise HTTPException(503, "Model not loaded. Run: python -m src.model.train --quick")
    return _meta.get("metrics", {})


@app.post("/predict", response_model=PredictResponse)
def predict(req: FlightRequest) -> PredictResponse:
    if _estimator is None:
        raise HTTPException(503, "Model not loaded. Run training first.")

    frame = _request_to_frame(req)

    if _model_type == "keras":
        X = _preprocessor.transform(frame).astype(np.float32)
        prob = float(_estimator.predict(reshape_for_sequence_models(X), verbose=0).ravel()[0])
    else:
        prob = float(_estimator.predict_proba(frame)[0][config.DELAYED_CLASS])

    decision_threshold = float((_meta or {}).get("threshold", 0.5))
    delayed = prob >= decision_threshold
    if prob >= 0.7:
        risk = "high"
    elif prob >= 0.4:
        risk = "medium"
    else:
        risk = "low"

    return PredictResponse(
        delayed=delayed,
        delay_probability=round(prob, 4),
        risk_level=risk,
        model=_meta["model_name"],
        metrics=_meta.get("metrics"),
    )


def main() -> None:
    import uvicorn

    uvicorn.run("src.api.app:app", host=config.API_HOST, port=config.API_PORT, reload=False)


if __name__ == "__main__":
    main()
