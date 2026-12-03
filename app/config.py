"""Konfigurasi service, dibaca dari environment variable."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    api_key: str
    model_path: Path
    model_name: str
    max_text_chars: int
    max_title_chars: int


def load_settings() -> Settings:
    api_key = os.environ.get("API_KEY", "").strip()
    if not api_key:
        # Sengaja gagal keras: jangan pernah jalan tanpa kunci / dengan kunci default.
        raise RuntimeError("Environment variable API_KEY wajib diisi (static security key).")

    model_path = Path(os.environ.get("MODEL_PATH", ROOT_DIR / "model" / "sentiment_model.joblib"))
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    return Settings(
        api_key=api_key,
        model_path=model_path,
        model_name=os.environ.get("MODEL_NAME", "sentiment-tfidf-logreg"),
        max_text_chars=int(os.environ.get("MAX_TEXT_CHARS", "10000")),
        max_title_chars=int(os.environ.get("MAX_TITLE_CHARS", "500")),
    )
