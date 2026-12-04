"""Pelatihan model prediksi kemacetan koridor arteri Bandung (Kelompok 1 AOL AI).

Fitur hanya konteks yang sudah diketahui sebelum berangkat:
corridor_name, hour_of_day, is_weekend, weather_condition.
Kolom volume, V/C ratio, dan kecepatan tidak dipakai karena
label dibuat dari kolom-kolom itu (label leakage) dan baru diketahui setelah kejadian.

Cara jalan:
    python train.py dataset_traffic_bandung_2400.csv
Keluaran: model.joblib dan metrik_model.json
"""
import sys
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report, confusion_matrix

SEED = 42
KATEGORI = ["corridor_name", "weather_condition"]
NUMERIK = ["hour_of_day", "is_weekend"]
TARGET = "congestion_level"
KELAS = ["Lancar", "Padat Merayap", "Macet Total"]


def main(path_csv):
    df = pd.read_csv(path_csv)
    X, y = df[KATEGORI + NUMERIK], df[TARGET]

    # 80% data latih, 20% data uji, proporsi kelas dijaga
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pra = ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), KATEGORI),
        ("numerik", "passthrough", NUMERIK),
    ])
    pipa = Pipeline([
        ("pra", pra),
        ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
    ])

    # Tuning memakai 5-Fold CV, hanya pada data latih
    grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [6, 8, 10, None],
        "model__min_samples_leaf": [1, 3, 5, 10],
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipa, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_latih, y_latih)
    model = gs.best_estimator_
    print("Parameter terbaik:", gs.best_params_)
    print("Macro F1 (5-Fold CV, data latih):", round(gs.best_score_, 4))

    # Data uji dipakai sekali di sini
    pred = model.predict(X_uji)
    hasil = {
        "parameter_terbaik": {k: (None if v is None else int(v)) for k, v in gs.best_params_.items()},
        "macro_f1_cv": round(float(gs.best_score_), 4),
        "akurasi_uji": round(float(accuracy_score(y_uji, pred)), 4),
        "macro_f1_uji": round(float(f1_score(y_uji, pred, average="macro")), 4),
        "recall_macet_total_uji": round(float(recall_score(y_uji, pred, labels=["Macet Total"], average=None)[0]), 4),
        "jumlah_data_latih": int(len(X_latih)),
        "jumlah_data_uji": int(len(X_uji)),
    }
    print("\nHasil pada data uji:")
    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    print("\n", classification_report(y_uji, pred, digits=3))
    print(pd.DataFrame(confusion_matrix(y_uji, pred, labels=KELAS), index=KELAS, columns=KELAS))

    joblib.dump(model, "model.joblib")
    with open("metrik_model.json", "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)
    print("\nModel disimpan ke model.joblib")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Pemakaian: python train.py dataset_traffic_bandung_2400.csv")
    main(sys.argv[1])
