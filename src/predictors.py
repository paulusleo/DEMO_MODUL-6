"""
BACKEND dashboard: semua urusan memuat model & membuat prediksi ada di file ini.
Dipakai oleh 2 "frontend":
  - src/app.py        -> dashboard Streamlit
  - flask_app/app.py  -> web Flask (model ekstra: tulisan tangan angka)

Prinsip penting deployment: data baru harus di-preprocessing SAMA PERSIS seperti saat training.
"""
import os
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

_KERAS_LOAD_LOCK = threading.RLock()

os.environ.setdefault("USE_TORCH", "0")              # transformers cukup pakai TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # sembunyikan log TensorFlow yang ramai

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

# file utama tiap model (kalau file ini ada, model dianggap siap dipakai)
MODEL_FILES = {
    "citra": MODEL_DIR / "citra" / "model_citra.keras",
    "teks": MODEL_DIR / "teks" / "tf_model.h5",
    "tabular": MODEL_DIR / "tabular" / "model_tabular.zip",
    "digit": MODEL_DIR / "digit" / "model_digit.keras",
}
EXPORT_ZIP = {   # nama zip hasil export dari Colab
    "citra": "export_citra.zip",
    "teks": "export_teks.zip",
    "tabular": "export_tabular.zip",
    "digit": "export_digit.zip",
}


def model_ready(name: str) -> bool:
    return MODEL_FILES[name].exists()


def _load_keras_model(path):
    """Load file .keras. Kalau gagal karena versi Keras di laptop lebih lama daripada di Colab
    (mis. Colab Keras 3.13 menambah opsi 'quantization_config' yang belum dikenal Keras 3.12),
    opsi baru yang isinya kosong (None) dibuang dari config lalu model dimuat ulang."""
    import tensorflow as tf
    with _KERAS_LOAD_LOCK:
        try:
            return tf.keras.models.load_model(path)
        except (TypeError, ValueError) as err:
            if "quantization_config" not in str(err):
                raise
        import json, tempfile, zipfile

        def clean(obj):
            if isinstance(obj, dict):
                return {k: clean(v) for k, v in obj.items() if not (k == "quantization_config" and v is None)}
            if isinstance(obj, list):
                return [clean(v) for v in obj]
            return obj

        tmp = Path(tempfile.gettempdir()) / f"fixed_{Path(path).name}"
        with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "config.json":
                    data = json.dumps(clean(json.loads(data))).encode()
                zout.writestr(item, data)
        return tf.keras.models.load_model(tmp)


def load_info(name: str) -> dict:
    """Baca info_<nama>.json (nama kelas, akurasi, riwayat training, dll)."""
    path = MODEL_DIR / name / f"info_{name}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 1) KLASIFIKASI CITRA — MobileNetV2 (rock / paper / scissors)
# ============================================================
def load_image_model():
    return _load_keras_model(MODEL_FILES["citra"])


def predict_image(model, img: Image.Image, info: dict) -> dict:
    """Gambar -> {kelas: probabilitas}.
    Preprocessing = training: RGB, resize ke 160x160, piksel 0-255.
    (preprocess_input MobileNetV2 sudah ada DI DALAM model, jadi tidak dibagi 255 di sini.)"""
    size = tuple(info.get("img_size", [160, 160]))
    img = ImageOps.exif_transpose(img).convert("RGB").resize(size)
    arr = np.asarray(img, dtype=np.float32)[None, ...]          # (1, 160, 160, 3)
    prob = model.predict(arr, verbose=0)[0]
    names = info.get("class_names", ["paper", "rock", "scissors"])
    return {c: float(p) for c, p in zip(names, prob)}


# ============================================================
# 2) ANALISIS SENTIMEN TEKS — BERT (negative / neutral / positive)
# ============================================================
def load_text_model():
    from transformers import BertTokenizerFast, TFBertForSequenceClassification
    folder = str(MODEL_DIR / "teks")
    tokenizer = BertTokenizerFast.from_pretrained(folder)       # tokenizer yang SAMA dengan training
    model = TFBertForSequenceClassification.from_pretrained(folder)
    return tokenizer, model


def predict_texts(tokenizer, model, texts, info: dict, batch_size: int = 32) -> pd.DataFrame:
    """List teks -> tabel prediksi + probabilitas tiap kelas."""
    import tensorflow as tf
    labels = info.get("labels", ["negative", "neutral", "positive"])
    max_len = info.get("max_len", 128)
    texts = ["" if pd.isna(t) else str(t) for t in texts]
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, padding=True,
                        max_length=max_len, return_tensors="tf")
        logits = model(dict(enc), training=False).logits
        probs.append(tf.nn.softmax(logits, axis=1).numpy())
    probs = np.vstack(probs) if probs else np.zeros((0, len(labels)))
    out = pd.DataFrame(probs, columns=[f"prob_{l}" for l in labels])
    out.insert(0, "keyakinan", probs.max(axis=1) if len(probs) else [])
    out.insert(0, "prediksi", [labels[i] for i in probs.argmax(axis=1)] if len(probs) else [])
    out.insert(0, "ulasan", texts)
    return out


# ============================================================
# 3) DATA TABULAR — TabNet (income > 50K?)
# ============================================================
def load_tabular_model():
    import warnings
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier
    clf = TabNetClassifier()
    clf.load_model(str(MODEL_FILES["tabular"]))
    with warnings.catch_warnings():   # beda versi scikit-learn Colab vs laptop -> cuma peringatan, aman
        warnings.simplefilter("ignore")
        prep = joblib.load(MODEL_DIR / "tabular" / "preprocess_tabular.pkl")   # encoder + scaler dari training
    return clf, prep


def prepare_tabular(df_raw: pd.DataFrame, prep: dict) -> np.ndarray:
    """Data mentah -> matriks angka, dengan langkah yang sama seperti di notebook training:
    kategori kosong -> 'Unknown', LabelEncoder per kolom kategorik, StandardScaler kolom numerik."""
    features, num_cols, cat_cols = prep["features"], prep["num_cols"], prep["cat_cols"]
    missing = [c for c in features if c not in df_raw.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ada di data: {missing}")
    df = df_raw[features].copy()
    scaler = prep["scaler"]
    for k, c in enumerate(num_cols):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(scaler.mean_[k])
    for c in cat_cols:
        enc = prep["encoders"][c]
        known = set(enc.classes_)
        fallback = "Unknown" if "Unknown" in known else enc.classes_[0]
        s = df[c].astype(object).where(df[c].notna(), "Unknown").astype(str).str.strip()
        df[c] = enc.transform(s.where(s.isin(known), fallback))   # kategori asing -> fallback
    X = df.values.astype(np.float64)
    num_idx = [features.index(c) for c in num_cols]
    X[:, num_idx] = scaler.transform(X[:, num_idx])
    return X


def predict_tabular(clf, prep: dict, df_raw: pd.DataFrame) -> np.ndarray:
    """Kembalikan probabilitas income >50K untuk tiap baris."""
    return clf.predict_proba(prepare_tabular(df_raw, prep))[:, 1]


# ============================================================
# 4) MODEL EKSTRA — CNN tulisan tangan angka (MNIST)
# ============================================================
def load_digit_model():
    return _load_keras_model(MODEL_FILES["digit"])


def preprocess_digit(img: Image.Image):
    """Gambar angka bebas -> array 28x28 bergaya MNIST (angka putih, latar hitam, di tengah).
    Kembalikan None kalau gambar kosong."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.mean() > 127:            # latar terang (mis. foto kertas) -> dibalik jadi latar hitam
        a = 255.0 - a
    a[a < 60] = 0                 # buang noise tipis
    if a.max() == 0:
        return None
    rows, cols = np.where(a > 0)
    a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]   # crop ke kotak angka
    h, w = a.shape
    scale = 20.0 / max(h, w)      # MNIST: angka muat di kotak 20x20
    new = Image.fromarray(a.astype(np.uint8)).resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.float32)
    nh, nw = new.size[1], new.size[0]
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = np.asarray(new, dtype=np.float32)
    # geser supaya pusat massa ada di tengah (seperti MNIST asli)
    total = canvas.sum()
    cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
    cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
    canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return canvas / 255.0


def predict_digit(model, img: Image.Image):
    """Kembalikan (probabilitas 10 angka, gambar 28x28 yang dilihat model) atau (None, None)."""
    arr = preprocess_digit(img)
    if arr is None:
        return None, None
    prob = model.predict(arr[None, ..., None], verbose=0)[0]
    return prob.astype(float), arr