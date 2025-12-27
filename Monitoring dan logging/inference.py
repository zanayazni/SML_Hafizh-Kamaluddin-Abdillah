import time
import os
from typing import List, Dict, Any

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from dotenv import load_dotenv

from prometheus_exporter import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    THROUGHPUT,
    update_system_metrics,
)

load_dotenv()

MODEL_URI = os.getenv("MLFLOW_MODEL_URI")
if MODEL_URI is None:
    raise RuntimeError("MLFLOW_MODEL_URI tidak ditemukan di file .env")

print(f"[INFO] Loading model from: {MODEL_URI}")

EXPECTED_COLUMNS = [
    "temp_max",
    "temp_min",
    "precipitation",
    "wind",
]

LABEL_MAPPING = {"drizzle": 0, "fog": 1, "rain": 2, "snow": 3, "sun": 4}
INVERSE_LABEL_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.dropna()
    df = df.drop_duplicates()

    # `weather` adalah target, bukan fitur. Jika ikut terkirim, buang.
    if "weather" in df.columns:
        df = df.drop(columns=["weather"])

    if "date" in df.columns:
        df = df.drop(columns=["date"])

    missing = [c for c in MODEL_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Kolom fitur belum lengkap. Missing: {missing}")

    # Pastikan urutan kolom sama persis seperti saat model fit
    df = df[MODEL_FEATURE_COLUMNS]

    return df

model = mlflow.sklearn.load_model(MODEL_URI)
MODEL_FEATURE_COLUMNS = list(getattr(model, "feature_names_in_", EXPECTED_COLUMNS))
print(f"[INFO] Model feature order: {MODEL_FEATURE_COLUMNS}")

app = FastAPI(
    title="Seattle Weather Inference API",
    description="Inference API with Monitoring & Logging",
)

class PredictRequest(BaseModel):
    inputs: List[Dict[str, Any]]

@app.post("/predict")
def predict(request: PredictRequest):
    start_time = time.time()

    REQUEST_COUNT.inc()
    THROUGHPUT.inc()

    try:
        df_raw = pd.DataFrame(request.inputs)

        df_processed = preprocess_df(df_raw)

        preds = model.predict(df_processed)

        batch_size = len(df_processed)

    except Exception as e:
        latency = time.time() - start_time
        REQUEST_LATENCY.observe(latency)
        raise HTTPException(status_code=500, detail=str(e))

    latency = time.time() - start_time
    REQUEST_LATENCY.observe(latency)

    preds_list = preds.tolist() if hasattr(preds, "tolist") else list(preds)

    # Konversi prediksi numerik -> label string weather
    def _to_label(value: Any) -> str:
        try:
            idx = int(value)
        except Exception:
            idx = int(float(value))

        if idx not in INVERSE_LABEL_MAPPING:
            raise HTTPException(status_code=500, detail=f"Prediksi label tidak dikenal: {value}")
        return INVERSE_LABEL_MAPPING[idx]

    preds_list = [_to_label(v) for v in preds_list]

    return JSONResponse(
        {
            "predictions": preds_list,
            "latency_seconds": latency,
            "n_samples": len(preds_list),
            "batch_size": batch_size,
        }
    )

@app.get("/metrics")
def metrics():
    update_system_metrics()
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
