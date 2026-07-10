"""
modelling.py  (Versi MLProject – Kriteria 3)
============================================
Simpan file ini sebagai 'modelling.py' di dalam folder MLProject/

Perubahan dari versi Kriteria 2:
  1. TRACKING_URI  dibaca dari env variable MLFLOW_TRACKING_URI
     (ditetapkan oleh ci.yml), dengan fallback ke server lokal.
  2. EXPERIMENT    dibaca dari env variable MLFLOW_EXPERIMENT_NAME.
  3. DATA_DIR      menggunakan os.path.dirname(__file__) agar path
     selalu relatif terhadap lokasi file ini, bukan CWD proses.

Cara menjalankan LOKAL (setelah MLflow UI aktif):
    mlflow run ./MLProject --env-manager=local

Cara menjalankan LANGSUNG (untuk debug):
    python MLProject/modelling.py

CATATAN: Ganti "NAMA_KAMU" di EXPERIMENT_DEFAULT dengan username Dicoding Anda.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # wajib untuk CI (non-interactive backend)

import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI
# Default digunakan saat lokal; env var dipakai saat di CI.
# ============================================================

# 1. Tracking URI — baca env var, fallback ke server lokal
TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000/"
)

# 2. Experiment name — baca env var, fallback ke default
EXPERIMENT_DEFAULT = "Eksperimen-Renisa-Assyifa-Putri"    # ← GANTI NAMA_KAMU
EXPERIMENT = os.environ.get(
    "MLFLOW_EXPERIMENT_NAME",
    EXPERIMENT_DEFAULT
)

# 3. Path dataset — selalu relatif ke lokasi file ini (__file__)
#    Benar apapun working directory saat dijalankan
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "telco_churn_preprocessing"
)

RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("  MODELLING.PY  –  Versi MLProject (Kriteria 3)")
    print("=" * 60)
    print(f"\n[INFO] Tracking URI  : {TRACKING_URI}")
    print(f"[INFO] Experiment    : {EXPERIMENT}")
    print(f"[INFO] Data Dir      : {DATA_DIR}")

    # --------------------------------------------------------
    # 1. SETUP MLFLOW
    # --------------------------------------------------------
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # --------------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------------
    print(f"\n[INFO] Memuat dataset ...")

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"\n[ERROR] Folder dataset tidak ditemukan: {DATA_DIR}\n"
            "Pastikan folder telco_churn_preprocessing/ ada di dalam MLProject/"
        )

    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    X_test  = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze("columns")
    y_test  = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze("columns")

    print(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
    print(f"  X_test  : {X_test.shape}    y_test  : {y_test.shape}")

    # --------------------------------------------------------
    # 3. AKTIFKAN MLFLOW AUTOLOG
    # --------------------------------------------------------
    mlflow.autolog(
        log_input_examples   = False,
        log_model_signatures = True,
        silent               = False,
    )
    print("\n[INFO] MLflow autolog diaktifkan ✓")

    # --------------------------------------------------------
    # 4. TRAINING & LOGGING
    # --------------------------------------------------------
    print("\n[INFO] Memulai training ...")

    with mlflow.start_run(run_name="ci-autolog-run") as run:

        model = RandomForestClassifier(
            n_estimators      = 100,
            max_depth         = None,
            min_samples_split = 2,
            random_state      = RANDOM_STATE,
            n_jobs            = -1,
        )

        # autolog merekam params + metrics + model secara otomatis
        model.fit(X_train, y_train)

        # --------------------------------------------------------
        # 5. EVALUASI
        # --------------------------------------------------------
        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        prec   = precision_score(y_test, y_pred, average="macro")
        rec    = recall_score(y_test, y_pred, average="macro")
        f1     = f1_score(y_test, y_pred, average="macro")

        print("\n" + "=" * 60)
        print("HASIL EVALUASI  –  Test Set")
        print("=" * 60)
        print(f"  Accuracy   : {acc:.4f}")
        print(f"  Precision  : {prec:.4f}  (macro avg)")
        print(f"  Recall     : {rec:.4f}  (macro avg)")
        print(f"  F1 Score   : {f1:.4f}  (macro avg)")
        print()
        print("Classification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=["No Churn (0)", "Churn (1)"]
        ))

        print(f"[INFO] Run ID     : {run.info.run_id}")
        print(f"[INFO] Experiment : {EXPERIMENT}")

    print("\n" + "=" * 60)
    print("[SUKSES] modelling.py (MLProject) selesai tanpa error!")
    print("=" * 60)


if __name__ == "__main__":
    main()
