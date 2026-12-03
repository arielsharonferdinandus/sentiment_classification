import os

os.environ["API_KEY"] = "test-key-123"  # harus di-set sebelum app di-import

import pytest
from fastapi.testclient import TestClient

from app.main import app

H = {"x-api-key": "test-key-123"}
EXPECTED_KEYS = {"model_name", "model_version", "label", "score", "threshold", "status"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # menjalankan lifespan -> load joblib
        yield c


def test_health_no_auth(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_positive(client):
    r = client.post("/predict", headers=H, json={"title": "Best game", "text": "Stunning graphics, super fun, highly recommend!"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == EXPECTED_KEYS
    assert body["label"] == "positive" and body["status"] == "ok"
    assert 0 <= body["score"] <= 1 and body["score"] >= body["threshold"]
    assert len(body["model_version"]) == 12


def test_predict_negative(client):
    r = client.post("/predict", headers=H, json={"title": "Waste", "text": "Crashes constantly, scratched disc, want a refund."})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "negative" and body["score"] < body["threshold"]


def test_title_optional(client):
    r = client.post("/predict", headers=H, json={"text": "Absolutely love this game"})
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_text_mandatory(client):
    r = client.post("/predict", headers=H, json={"title": "only title"})
    assert r.status_code == 422 and r.json()["status"] == "error"


def test_blank_text_rejected(client):
    r = client.post("/predict", headers=H, json={"text": "   "})
    assert r.status_code == 422


def test_missing_key(client):
    r = client.post("/predict", json={"text": "hello"})
    assert r.status_code == 401 and r.json() == {"status": "error", "detail": "Invalid or missing API key"}


def test_wrong_key(client):
    r = client.post("/predict", headers={"x-api-key": "salah"}, json={"text": "hello"})
    assert r.status_code == 401


def test_deterministic(client):
    p = {"title": "ok", "text": "Decent story but a bit repetitive."}
    assert client.post("/predict", headers=H, json=p).json() == client.post("/predict", headers=H, json=p).json()


def test_swagger_available(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "x-api-key" in str(spec["components"]["securitySchemes"])
