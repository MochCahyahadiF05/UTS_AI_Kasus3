import numpy as np
import pandas as pd

UKURAN = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]

KATEGORI = ["island", "sex"]
INPUT = UKURAN + KATEGORI
NUMERIK = UKURAN + ["rasio_paruh"]


def buat_fitur(data):
    hasil = data[INPUT].copy()

    for kolom in UKURAN:
        angka = pd.to_numeric(hasil[kolom], errors="coerce")
        hasil[kolom] = angka.where((angka > 0) & np.isfinite(angka))

    hasil["rasio_paruh"] = (
        hasil["bill_length_mm"] / hasil["bill_depth_mm"]
    )

    return hasil
