from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fitur import INPUT, KATEGORI, NUMERIK, buat_fitur


def bagi_data(df):
    X = df[INPUT]
    y = df["species"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def buat_pipeline(model):
    proses_angka = Pipeline([
        ("isi_kosong", SimpleImputer(strategy="median")),
        ("scaling", StandardScaler())
    ])

    proses_kategori = Pipeline([
        ("isi_kosong", SimpleImputer(strategy="most_frequent")),
        ("encoding", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("angka", proses_angka, NUMERIK),
        ("kategori", proses_kategori, KATEGORI)
    ])

    return Pipeline([
        ("fitur", FunctionTransformer(buat_fitur, validate=False)),
        ("preprocessing", preprocessing),
        ("model", model)
    ])


def latih_model():
    df = pd.read_csv("dataset/kasus03_penguins.csv")
    X_train, X_test, y_train, y_test = bagi_data(df)

    kandidat = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    hasil_cv = {}

    # Membandingkan kedua model pada data latih
    for nama, algoritma in kandidat.items():
        pipeline = buat_pipeline(algoritma)

        skor = cross_val_score(
            pipeline, X_train, y_train,
            cv=cv,
            scoring="f1_macro"
        )

        hasil_cv[nama] = skor.mean()
        print(f"{nama}: rata-rata F1-macro = {skor.mean():.4f}")

    # Melatih ulang model dengan skor validasi tertinggi
    nama_terbaik = max(hasil_cv, key=hasil_cv.get)
    model = buat_pipeline(kandidat[nama_terbaik])
    model.fit(X_train, y_train)

    # Menggunakan satu hasil prediksi untuk seluruh metrik uji
    prediksi = model.predict(X_test)
    kelas = model.classes_.tolist()

    akurasi = accuracy_score(y_test, prediksi)
    laporan = classification_report(
        y_test, prediksi, labels=kelas,
        output_dict=True, zero_division=0
    )
    matriks = confusion_matrix(y_test, prediksi, labels=kelas)

    print("\nModel terbaik:", nama_terbaik)
    print(f"Akurasi data uji: {akurasi:.2%}")
    print(f"F1-macro data uji: {laporan['macro avg']['f1-score']:.4f}")

    print("\nMetrik per spesies:")
    print(pd.DataFrame({k: laporan[k] for k in kelas}).T.round(4))

    print("\nConfusion matrix: baris = aktual, kolom = prediksi")
    print(pd.DataFrame(matriks, index=kelas, columns=kelas))

    bundle = {
        "pipeline": model,
        "nama_model": nama_terbaik,
        "kelas": kelas,
        "hasil_cv": hasil_cv,
        "akurasi": akurasi,
        "laporan": laporan,
        "matriks": matriks,
        "pulau": sorted(X_train["island"].dropna().unique().tolist())
    }

    Path("models").mkdir(exist_ok=True)
    joblib.dump(bundle, "models/penguin.joblib")
    print("\nModel tersimpan di models/penguin.joblib")


if __name__ == "__main__":
    latih_model()
