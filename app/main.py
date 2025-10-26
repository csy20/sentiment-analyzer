from __future__ import annotations

import pathlib
from typing import Dict, Optional

import joblib
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .views import render_form


ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"


class SentimentRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    label: str
    confidence: float


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train one first with `python train.py`."
        )
    return joblib.load(MODEL_PATH)


app = FastAPI(title="Natural-Language Sentiment Analyzer", version="1.0.0")
pipeline = None


@app.on_event("startup")
def startup_event() -> None:
    global pipeline
    pipeline = load_model()


def format_label(raw_label) -> str:
    positive_tokens = {"1", "true", "positive", "pos"}
    negative_tokens = {"0", "false", "negative", "neg"}
    if isinstance(raw_label, (int, float)):
        return "positive" if raw_label > 0 else "negative"
    lowered = str(raw_label).strip().lower()
    if lowered in positive_tokens:
        return "positive"
    if lowered in negative_tokens:
        return "negative"
    return str(raw_label)


def predict(text: str) -> Dict[str, Optional[float]]:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    proba = getattr(pipeline, "predict_proba", None)
    labels = pipeline.predict([text])
    label = format_label(labels[0])
    confidence = None
    if callable(proba):
        probs = pipeline.predict_proba([text])[0]
        # Assuming binary labels with classes sorted as pipeline.classes_
        class_idx = list(pipeline.classes_).index(labels[0])
        confidence = float(probs[class_idx])
    return {"label": label, "confidence": confidence}


@app.get("/", response_class=HTMLResponse)
def home():
    return render_form()


@app.post("/predict", response_model=SentimentResponse)
def predict_endpoint(payload: SentimentRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    result = predict(payload.text)
    if result["confidence"] is None:
        raise HTTPException(status_code=500, detail="Model does not support probability estimates.")
    return SentimentResponse(**result)


@app.post("/predict-form")
def predict_form(text: str = Form(...)):
    if not text.strip():
        return render_form(text=text, error="Please enter some text.")
    try:
        result = predict(text)
    except HTTPException as err:
        return render_form(text=text, error=err.detail)
    label = result["label"].title()
    confidence = result["confidence"]
    return render_form(text=text, prediction=label, confidence=confidence)


@app.get("/health")
def healthcheck():
    status = "ready" if pipeline is not None else "initializing"
    return {"status": status}
