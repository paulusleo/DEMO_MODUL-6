# Lab Assignment Modul 6 — Dashboard Model Modul 5 + Model Ekstra (Flask)

## Isi proyek
```
dashboard-modul6/
├── pyproject.toml            daftar library + perintah pdm run
├── .streamlit/config.toml    warna tema dashboard
├── src/app.py                dashboard Streamlit (tampilan)
├── src/predictors.py         load model + preprocessing + prediksi (backend)
├── flask_app/app.py          web Flask model ekstra + REST API
├── flask_app/templates/index.html   halaman kanvas gambar angka
├── models/citra|teks|tabular|digit/ taruh hasil export dari Colab di sini
└── notebooks/                notebook Modul 5 (sudah ditambah sel export) + notebook model ekstra MNIST
```

## Langkah 1 — Buat file model di Google Colab
Buka & jalankan SEMUA sel notebook di folder `notebooks/` (GPU). Sel terakhir yang baru otomatis men-download zip:

| Notebook | Hasil download | Ekstrak ke |
|---|---|---|
| LabAssignment_Modul5_Task1_Image_MobileNetV2 | export_citra.zip (~10 MB) | `models/citra/` |
| LabAssignment_Modul5_Task2_Text_BERT | export_teks.zip (~400 MB) | `models/teks/` |
| LabAssignment_Modul5_Task3_Tabular_TabNet | export_tabular.zip (<1 MB) | `models/tabular/` |
| ModelEkstra_Modul6_MNIST_CNN | export_digit.zip (~5 MB) | `models/digit/` |

Ekstrak **isinya** langsung ke folder tujuan (jangan sampai jadi `models/citra/export_citra/...`).
Untuk tabular, file `model_tabular.zip` di dalamnya JANGAN diekstrak.

## Langkah 2 — Install library dengan PDM
Buka terminal di folder `dashboard-modul6`:
```
pdm install
```
(pertama kali agak lama, TensorFlow + PyTorch cukup besar). Python yang didukung: 3.10 – 3.13.

## Langkah 3 — Jalankan
```
pdm run dashboard      ->  http://localhost:8501   (dashboard Streamlit, 3 model + ekstra)
pdm run flask          ->  http://localhost:5000   (web Flask model ekstra, buka di terminal ke-2)
```

## Contoh memanggil REST API Flask (tanpa browser)
```
curl -X POST -F "file=@angka7.png" http://localhost:5000/api/predict
```
