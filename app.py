import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.title("Klasifikasi Spesies Penguin")


@st.cache_resource
def muat_model():
    return joblib.load("models/penguin.joblib")


bundle = muat_model()
model = bundle["pipeline"]
kelas = bundle["kelas"]

tab_prediksi, tab_evaluasi = st.tabs(["Prediksi", "Evaluasi Model"])

with tab_prediksi:
    with st.form("form_penguin"):
        pulau = st.selectbox("Pulau pengamatan", bundle["pulau"])
        sex = st.selectbox("Jenis kelamin", ["male", "female", "Belum diketahui"])

        panjang = st.number_input("Panjang paruh (mm)", min_value=0.1, value=40.0)
        kedalaman = st.number_input("Kedalaman paruh (mm)", min_value=0.1, value=18.0)
        sirip = st.number_input("Panjang sirip (mm)", min_value=0.1, value=185.0)
        massa = st.number_input("Massa tubuh (gram)", min_value=0.1, value=3700.0)

        tombol = st.form_submit_button("Prediksi spesies")

    if tombol:
        data_baru = pd.DataFrame([{
            "island": pulau,
            "sex": np.nan if sex == "Belum diketahui" else sex,
            "bill_length_mm": panjang,
            "bill_depth_mm": kedalaman,
            "flipper_length_mm": sirip,
            "body_mass_g": massa
        }])

        peluang = model.predict_proba(data_baru)[0]
        spesies = kelas[peluang.argmax()]

        st.success(f"Hasil prediksi: {spesies}")
        st.dataframe(pd.DataFrame({
            "Spesies": kelas,
            "Probabilitas": [f"{p:.2%}" for p in peluang]
        }), hide_index=True)

with tab_evaluasi:
    st.write("Model terpilih:", bundle["nama_model"])
    st.metric("Akurasi data uji", f"{bundle['akurasi']:.2%}")
    st.metric("F1-macro data uji", f"{bundle['laporan']['macro avg']['f1-score']:.4f}")

    st.write("Perbandingan F1-macro validasi")
    st.dataframe(pd.Series(bundle["hasil_cv"], name="F1-macro"))

    st.write("Confusion matrix — baris aktual, kolom prediksi")
    st.dataframe(pd.DataFrame(bundle["matriks"], index=kelas, columns=kelas))
