"""
MODEL EKSTRA — Web Flask untuk menebak angka tulisan tangan (CNN MNIST)
Jalankan dari folder proyek:   pdm run flask     (atau: python flask_app/app.py)
Lalu buka http://localhost:5000

Route:
  GET  /             -> halaman web (kanvas untuk menggambar angka)
  POST /api/predict  -> REST API: terima gambar, balas JSON berisi tebakan
  GET  /api/info     -> info model (akurasi, dataset)
"""
import base64
import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

# pakai backend yang sama dengan dashboard Streamlit (src/predictors.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import predictors as P  # noqa: E402

app = Flask(__name__)
_model = None
_model_lock = threading.Lock()


def _load_digit_art_b64() -> str:
    art_path = Path(__file__).resolve().parent.parent / "src" / "assets" / "icon_digit_3d.png"
    if not art_path.exists():
        return ""
    return base64.b64encode(art_path.read_bytes()).decode("ascii")


_DIGIT_ART_B64 = _load_digit_art_b64()


def get_model():
    """Load model sekali saja dengan lock aman, lalu dipakai ulang."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                m = P.load_digit_model()
                try:
                    m.predict(np.zeros((1, 28, 28, 1), dtype=np.float32), verbose=0)
                except Exception:
                    pass
                _model = m
    return _model


def _start_flask_warmup():
    if os.environ.get("DASHBOARD_SKIP_WARMUP") == "1" or not P.model_ready("digit"):
        return

    def _bg():
        try:
            get_model()
        except Exception:
            pass

    threading.Thread(target=_bg, name="flask-digit-warmup", daemon=True).start()


_start_flask_warmup()


@app.route("/")
def index():
    info = P.load_info("digit")
    return render_template(
        "index.html",
        ready=P.model_ready("digit"),
        acc=info.get("test_accuracy"),
        model_name=info.get("model", "CNN"),
        digit_art_b64=_DIGIT_ART_B64,
    )


@app.route("/api/info")
def api_info():
    info = P.load_info("digit")
    return jsonify({k: info.get(k) for k in ["model", "dataset", "test_accuracy", "class_names"]})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not P.model_ready("digit"):
        return jsonify(error="File models/digit/model_digit.keras belum ada."), 503
    try:
        if "file" in request.files:                       # upload file (form-data)
            img = Image.open(request.files["file"].stream)
        else:                                             # gambar dari kanvas (base64 data URL)
            data_url = (request.get_json(silent=True) or {}).get("image", "")
            img = Image.open(io.BytesIO(base64.b64decode(data_url.split(",")[-1])))
    except Exception:
        return jsonify(error="Gambar tidak valid."), 400

    prob, arr = P.predict_digit(get_model(), img)
    if prob is None:
        return jsonify(error="Kanvas masih kosong — gambar sebuah angka dulu."), 400
    top = int(prob.argmax())
    return jsonify(
        digit=top,
        confidence=round(float(prob[top]), 4),
        probabilities=[round(float(p), 4) for p in prob],
        preview=(arr * 255).astype(int).tolist(),        # 28x28: gambar yang "dilihat" model
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
