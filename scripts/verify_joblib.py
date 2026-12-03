"""Verifikasi inferensi langsung dari file .joblib (tanpa API).

Input  : 2 fitur -> title (opsional), text (wajib)
Output : label, score (P(positive)), threshold

Contoh:
    python scripts/verify_joblib.py
    python scripts/verify_joblib.py --title "Great" --text "Loved every minute."
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # agar review_preprocess bisa di-import saat unpickle

import joblib
import sklearn

DEFAULT_MODEL = ROOT / "model" / "sentiment_model.joblib"
SAMPLES = [
    ("Best game this year", "Graphics are stunning and the gameplay is addictive. Highly recommend!", "positive"),
    ("Total waste of money", "Crashes constantly and the disc arrived scratched. I want a refund.", "negative"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--title", default=None)
    ap.add_argument("--text", default=None)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    trained = bundle.get("meta", {}).get("sklearn_version")
    print(f"scikit-learn runtime={sklearn.__version__} | trained={trained}")
    if trained != sklearn.__version__:
        print("PERINGATAN: versi berbeda, pasang versi sesuai requirements.txt")

    import pandas as pd
    pipe, thr, labels = bundle["pipeline"], float(bundle["threshold"]), bundle["labels"]

    def infer(title, text):
        p = float(pipe.predict_proba(pd.DataFrame({"title": [title], "text": [text]}))[0, 1])
        return {"label": labels[1] if p >= thr else labels[0], "score": p, "threshold": thr}

    if args.text is not None:
        print(json.dumps(infer(args.title or "", args.text), indent=2))
        return 0

    ok = True
    for title, text, expected in SAMPLES:
        r = infer(title, text)
        again = infer(title, text)
        passed = r["label"] == expected and r == again  # benar + deterministik
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] expected={expected:8s} got={r['label']:8s} score={r['score']:.6f}")
    print("threshold =", thr)
    print("VERIFIKASI", "BERHASIL" if ok else "GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
