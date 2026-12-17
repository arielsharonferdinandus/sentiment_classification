"""Memuat file .joblib dan menjalankan inferensi."""
import hashlib
import logging
import sys
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn

from .config import ROOT_DIR

logger = logging.getLogger("sentiment_api")

# review_preprocess.py harus bisa di-import karena pipeline mereferensikan prepare_texts.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class ModelService:
    def __init__(self, model_path: Path, model_name: str):
        if not model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.labels = {int(k): v for k, v in bundle["labels"].items()}  # {0: negative, 1: positive}
        self.model_name = model_name
        # versi = 12 karakter pertama SHA-256 file model -> berubah otomatis jika model diganti
        self.model_version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

        trained_with = bundle.get("meta", {}).get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            logger.warning("Model dilatih dengan scikit-learn %s, runtime %s (hasil bisa berbeda).",
                           trained_with, sklearn.__version__)
        logger.info("Model dimuat: %s version=%s threshold=%.4f", model_name, self.model_version, self.threshold)

    @mlflow.trace(name="predict")
    def predict(self, title: str, text: str) -> dict:
        df = pd.DataFrame({"title": [title], "text": [text]})
        score = float(self.pipeline.predict_proba(df)[0, 1])  # P(positive)
        label = self.labels[1] if score >= self.threshold else self.labels[0]
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "label": label,
            "score": score,
            "threshold": self.threshold,
            "status": "ok",
        }
