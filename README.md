# Workflow-CI — Harga Rumah Jabodetabek (MLflow Project & GitHub Actions)

Repository ini berisi implementasi Kriteria 3 (target Advance / 4 pts) menggunakan **MLflow Project** dan **GitHub Actions** untuk melatih ulang model regresi harga rumah Jabodetabek secara otomatis, menyimpan artefak model, serta membangun dan mem-push Docker image ke Docker Hub.

## Arsitektur CI Pipeline

```text
Push ke branch main / workflow_dispatch
        │
        ▼
mlflow run MLProject --env-manager=local
  ├─ Train HistGradientBoostingRegressor (random_state=42) pada log1p(harga_rupiah)
  ├─ Autolog ke MLflow tracking store (mlruns/) + metrik skala Rupiah
  └─ Ekspor model siap serving ke artifacts/model/ dan artifacts/metrics_latest.json
        │
        ▼
Verifikasi ringan mlflow.pyfunc.load_model("artifacts/model")
        │
        ├─► Upload artifacts/ & mlruns/ sebagai GitHub Actions artifact
        ├─► Commit & push artifacts/model/ + artifacts/metrics_latest.json ke branch main
        │
        ▼
mlflow models build-docker -m artifacts/model -n <username>/harga-rumah-jabodetabek:latest
        │
        ▼
Docker Hub (`:latest` dan `:<commit_sha>`)
```

## Struktur Repository

```text
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci_mlflow.yml
├── MLProject/
│   ├── MLProject
│   ├── conda.yaml
│   ├── modelling.py
│   ├── DataTraining_Rumah_preprocessing/
│   │   └── DataTraining_Rumah_preprocessing.csv
│   └── tautan_docker_hub.txt
├── artifacts/
│   ├── model/
│   └── metrics_latest.json
└── README.md
```

## Catatan Penting Skala Prediksi

- Model dilatih menggunakan transformasi target `np.log1p(harga_rupiah)`.
- Oleh karena itu, **output endpoint `/invocations` berada pada skala `log1p(harga_rupiah)`**.
- Untuk mengembalikan prediksi ke skala Rupiah pada sisi client/inference, terapkan transformasi balik:
  `harga_rupiah = np.clip(np.expm1(pred), 0, None)`.

## Setup GitHub Repository

1. **GitHub Secrets** (`Settings -> Secrets and variables -> Actions -> New repository secret`):
   - `DOCKERHUB_USERNAME`: username Docker Hub Anda.
   - `DOCKERHUB_TOKEN`: Personal Access Token (PAT) Docker Hub dengan izin *Read & Write*.
2. **Workflow Permissions** (`Settings -> Actions -> General -> Workflow permissions`):
   - Pilih **Read and write permissions** agar job CI dapat melakukan commit & push artefak model terbaru kembali ke branch `main`.
3. Tautan Docker Hub di `MLProject/tautan_docker_hub.txt` sudah diarahkan ke `farrelalfaqih/harga-rumah-jabodetabek`.

## Menjalankan Secara Lokal

```bash
# Menggunakan MLflow Project (dengan MLflow 3.x local file store)
export MLFLOW_ALLOW_FILE_STORE=true
export MLFLOW_TRACKING_URI="file://$(pwd)/mlruns"
mlflow run MLProject --env-manager=local
```

Pada PowerShell (Windows):

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
$env:MLFLOW_TRACKING_URI = (Resolve-Path ".").Path.Replace("\", "/")
$env:MLFLOW_TRACKING_URI = "file:///" + $env:MLFLOW_TRACKING_URI + "/mlruns"
mlflow run MLProject --env-manager=local
```

## Perintah Serving Model (Jembatan ke Kriteria 4)

Menjalankan via Docker image dari Docker Hub:

```bash
docker run -p 5001:8080 farrelalfaqih/harga-rumah-jabodetabek:latest
```

Atau menjalankan langsung dari artefak lokal tanpa Docker:

```bash
mlflow models serve -m artifacts/model -p 5001 --no-conda
```

Endpoint prediksi tersedia di `http://127.0.0.1:5001/invocations` (ingat: respons berada pada skala `log1p(harga_rupiah)`).
