# Amazon Video Games — Sentiment Classification

**Tujuan:** klasifikasi biner ulasan (negative = rating 1–2, positive = rating 4–5; rating 3 dibuang) dengan metrik utama **Macro-F1**.

## Data
Amazon Reviews 2023, kategori `Video_Games`, hanya ulasan dengan timestamp ≤ 31 Des 2019. Input = judul + teks ulasan.
File mentah dibaca **per baris via streaming** (tidak dimuat utuh); baris valid disampel acak (seed 42, rate 0.15) dan ditulis per chunk ke CSV, lalu dibaca kembali per chunk. Duplikat judul+teks dibuang sebelum split.

## Metode
`prepare_texts` (gabung `judul . teks`, buang HTML/URL, rapikan karakter berulang) → `HashingVectorizer` (uni+bigram, 2^21 fitur) → `TfidfTransformer` (sublinear) → `LogisticRegression(class_weight="balanced")`, ambang keputusan disetel untuk Macro-F1.

**Alasan:** cepat, hemat memori (tanpa kosakata, cocok data besar), baseline kuat untuk teks, reproducible (seed tetap), dan class weight + threshold mencegah model hanya unggul di kelas positif yang mayoritas.

## Pembagian Data
**Split temporal:** 85% ulasan terlama → train (332,060; 1998-12-18 s/d 2019-01-08), 15% terbaru → validasi (58,599; 2019-01-08 s/d 2019-12-31).
**Alasan:** meniru skenario nyata (melatih dari masa lalu, memprediksi ulasan baru), mencegah kebocoran dari masa depan, distribusi kelas validasi dibiarkan alami sehingga evaluasi jujur. Duplikat dibuang & diverifikasi tidak ada teks identik antar-split; idf, `C` (=8.0) dan threshold (=0.48) hanya dipelajari dari train (tuning memakai 10% terbaru dari train), validasi dipakai sekali untuk pelaporan.

## Hasil (data validasi)
**Macro-F1 = 0.9405** (threshold 0.50: 0.9399)

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8768 | 0.9313 | 0.9032 | 10,630 |
| positive | 0.9846 | 0.9710 | 0.9777 | 47,969 |

Confusion matrix [[TN, FP],[FN, TP]] (baris=aktual neg/pos): [[9900, 730], [1391, 46578]] — gambar: `model/confusion_matrix.png`.

## Menjalankan
1. Buka notebook di Colab → Run all (hasil dibuat otomatis: `model/sentiment_model.joblib`, `model/metrics.json`).
2. Muat model tanpa training ulang (butuh `review_preprocess.py` di folder yang sama):
```python
import joblib, review_preprocess as rp
b = joblib.load("model/sentiment_model.joblib")
rp.predict_sentiment(b, ["Great"], ["Loved every minute."])
```
`pip install -r requirements.txt` bila di luar Colab.


# Amazon Video Games Sentiment API

Backend FastAPI untuk model sentimen (TF-IDF + Logistic Regression, Macro-F1 validasi 0.9405).

## Struktur
```
app/                      FastAPI (main, schemas, model_service, config)
model/sentiment_model.joblib   model hasil export notebook
review_preprocess.py      wajib ada di root (dipakai saat unpickle model)
scripts/verify_joblib.py  verifikasi inferensi .joblib tanpa API
tests/test_api.py         10 tes API
postman/                  Postman collection
docs/openapi.json         spesifikasi OpenAPI (Swagger)
```

## 1. Export & verifikasi .joblib
Model sudah di-export oleh notebook ke `model/sentiment_model.joblib` (bundle: pipeline, threshold, labels, meta).
```bash
uv run --no-project python scripts/verify_joblib.py                                   # 2 sampel pos/neg + cek deterministik
uv run --no-project python scripts/verify_joblib.py --title "Great" --text "Loved it" # input sendiri
```
Input = 2 fitur (`title` opsional, `text` wajib). Output = `label`, `score` (P(positive)), `threshold`.

## 2. Menjalankan service
Prasyarat: [uv](https://docs.astral.sh/uv/) (`pip install uv` atau `curl -LsSf https://astral.sh/uv/install.sh | sh`) dan Python 3.11/3.12.
```bash
uv venv --python 3.11
source .venv/bin/activate                # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt       # scikit-learn dikunci 1.6.1 = versi training

export API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"   # Windows PowerShell: $env:API_KEY="..."
uvicorn app.main:app --port 8000
```
Tanpa activate venv: `API_KEY=... uv run --no-project uvicorn app.main:app --port 8000`
(`--no-project` karena proyek ini tidak punya `pyproject.toml`; uv memakai `.venv` yang sudah dibuat.)
Docker: `docker build -t sentiment-api . && docker run -e API_KEY=... -p 8000:8000 sentiment-api`

Service **menolak start** jika `API_KEY` tidak di-set. Swagger UI: `http://localhost:8000/docs` (tombol *Authorize* → isi `x-api-key`).

## 3. Endpoint
`POST /predict` — header wajib `x-api-key: <API_KEY>`

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `text` | string (1–10000) | **ya** | isi ulasan, tidak boleh kosong/spasi saja |
| `title` | string (≤500) | tidak | judul ulasan, default `""` |

```bash
curl -X POST http://localhost:8000/predict \
  -H "x-api-key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"title":"Best game this year","text":"Graphics are stunning and the gameplay is addictive."}'
```
Response `200`:
```json
{
  "model_name": "sentiment-tfidf-logreg",
  "model_version": "3aa0c83e927a",
  "label": "positive",
  "score": 0.9990951680953227,
  "threshold": 0.48,
  "status": "ok"
}
```
- `score` = probabilitas kelas positive; `label = positive` bila `score >= threshold`.
- `model_version` = 12 karakter pertama SHA-256 file model (otomatis berubah jika model diganti).
- `model_name` bisa diubah lewat env `MODEL_NAME`.

Error (semua berbentuk `{"status":"error","detail":...}`): `401` key salah/hilang, `422` input tidak valid, `413` input melebihi batas.
`GET /health` (tanpa auth) memeriksa model termuat.

## 4. Postman / Swagger
Import `postman/sentiment_api.postman_collection.json`, set variabel `base_url` dan `api_key`; tiap request berisi test otomatis.

## Tes
`requirements-dev.txt` = `requirements.txt` + `pytest` + `httpx` (hanya untuk menjalankan tes, tidak dibutuhkan untuk menjalankan API).
```bash
uv pip install -r requirements-dev.txt
API_KEY=test uv run --no-project pytest -q
```
