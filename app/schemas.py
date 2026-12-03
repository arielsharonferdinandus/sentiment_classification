from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Input = 2 fitur: `text` (WAJIB) dan `title` (opsional)."""

    text: str = Field(..., min_length=1, max_length=10000, description="Isi ulasan. **Wajib**.",
                      examples=["Graphics are stunning and the gameplay is addictive."])
    title: str = Field("", max_length=500, description="Judul ulasan. *Opsional* (default kosong).",
                       examples=["Best game this year"])

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text tidak boleh kosong")
        return v


class PredictResponse(BaseModel):
    model_name: str = Field(examples=["sentiment-tfidf-logreg"])
    model_version: str = Field(description="12 karakter pertama SHA-256 file model.", examples=["9b9c16336560"])
    label: Literal["positive", "negative"]
    score: float = Field(description="Probabilitas kelas positive (0–1).")
    threshold: float = Field(description="Ambang keputusan: label=positive jika score >= threshold.")
    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    detail: object
