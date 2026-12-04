"""MVP: kondisi kemacetan saat ini dan prediksi satu jam ke depan (HMM + pembanding RF).

Cara jalan (setelah eksperimen_b.py menghasilkan model_hmm.json dan model_rf_b.joblib):
    streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from hmm_model import KELAS, HMMSupervised, kategori_kecepatan

KORIDOR = {"Jl. Dr. Djunjunan (Pasteur)": 50, "Jl. Soekarno-Hatta": 55,
           "Jl. Ir. H. Djuanda (Dago)": 40, "Jl. Setiabudi": 40}   # kecepatan arus bebas (km/jam)
CUACA = ["Cerah", "Mendung", "Hujan Ringan", "Hujan Lebat"]
AMBANG = 0.50
BIAYA = np.array([[0, 1, 1], [1, 0, 1], [5, 2, 0]])   # baris = kelas sebenarnya, kolom = kelas diprediksi


@st.cache_resource
def muat():
    if not (os.path.exists("model_hmm.json") and os.path.exists("model_rf_b.joblib")):
        return None, None
    p = json.load(open("model_hmm.json", encoding="utf-8"))
    hmm = HMMSupervised(homogen=False)
    hmm.pi, hmm.B, hmm.A = np.array(p["pi"]), np.array(p["B"]), np.array(p["A_per_jam"])
    return hmm, joblib.load("model_rf_b.joblib")


def periksa_input(kecepatan, vf):
    if any((v is None) or np.isnan(v) for v in kecepatan):
        raise ValueError("Ada jam yang kecepatannya belum diisi.")
    if any(v < 0 or v > 120 for v in kecepatan):
        raise ValueError("Kecepatan harus di antara 0 dan 120 km/jam.")
    return [kategori_kecepatan(v / vf) for v in kecepatan]


st.set_page_config(page_title="Prediksi Kemacetan Bandung", layout="wide")
st.title("Prediksi Kemacetan Koridor Arteri Bandung")
st.caption("Kelompok 1 LB75, AOL Artificial Intelligence. Model dilatih pada data sintetis, jadi hasilnya perkiraan.")

hmm, rf = muat()
if hmm is None:
    st.error("Model belum ada. Jalankan dulu: python gen_data_b.py lalu python eksperimen_b.py")
    st.stop()

kiri, kanan = st.columns([1, 2])
with kiri:
    koridor = st.selectbox("Koridor", list(KORIDOR))
    hari = st.radio("Jenis hari", ["Weekday", "Weekend"], horizontal=True)
    cuaca = st.selectbox("Cuaca saat ini", CUACA)
    jam_kini = st.slider("Jam sekarang", 7, 21, 16)
    contoh = [42, 30, 28, 33, 40, 41, 39, 40, 41, 37, 25, 18, 15, 22, 35, 40]
    tabel = pd.DataFrame({"Jam": [f"{h:02d}.00" for h in range(6, jam_kini + 1)],
                          "Kecepatan teramati (km/jam)": contoh[: jam_kini - 5]})
    st.write("Kecepatan rata-rata yang teramati sejak 06.00")
    tabel = st.data_editor(tabel, disabled=["Jam"], hide_index=True, height=260)
    tombol = st.button("Prediksi", type="primary")

with kanan:
    if tombol:
        weekend = int(hari == "Weekend")
        try:
            obs = periksa_input(tabel["Kecepatan teramati (km/jam)"].astype(float).tolist(), KORIDOR[koridor])
        except ValueError as e:
            st.error(str(e)); st.stop()

        p_kini = hmm.filter(obs, weekend)[-1]
        p_depan = p_kini @ hmm.A[weekend, jam_kini - 6]
        x_rf = pd.DataFrame([dict(corridor_name=koridor, weather_condition=cuaca, jam_berikut=jam_kini + 1,
                                  is_weekend=weekend, obs=obs[-1], obs_lalu=obs[-2] if len(obs) > 1 else -1)])
        p_rf = rf.predict_proba(x_rf)[0]

        a, b = st.columns(2)
        with a:
            st.subheader(f"Saat ini ({jam_kini:02d}.00)")
            st.markdown(f"### {KELAS[int(p_kini.argmax())]}")
            for k, p in zip(KELAS, p_kini):
                st.progress(float(p), text=f"{k}: {p*100:.0f}%")
        with b:
            st.subheader(f"Prediksi {jam_kini+1:02d}.00 (HMM)")
            st.markdown(f"### {KELAS[int(p_depan.argmax())]}")
            for k, p in zip(KELAS, p_depan):
                st.progress(float(p), text=f"{k}: {p*100:.0f}%")

        if p_depan.max() < AMBANG:
            st.warning("Keyakinan model rendah (di bawah 50%). Perlu verifikasi lapangan.")
        if (p_depan @ BIAYA).argmin() == 2 and p_depan.argmax() != 2:
            st.warning(f"Waspada: peluang Macet Total {p_depan[2]*100:.0f}%. Dengan memperhitungkan biaya "
                       "kesalahan, kondisi ini diperlakukan sebagai Macet Total.")
        st.write(f"Pembanding Random Forest untuk {jam_kini+1:02d}.00: **{KELAS[int(p_rf.argmax())]}** "
                 f"({p_rf.max()*100:.0f}%)")
        st.line_chart(pd.DataFrame({"Kecepatan teramati (km/jam)": tabel["Kecepatan teramati (km/jam)"].astype(float).values},
                                   index=tabel["Jam"]), height=200)

st.info("Aplikasi ini memberi perkiraan dan bukan alat navigasi. Keputusan akhir ada pada pengguna. "
        "Model hanya mencakup empat koridor arteri pada jam 06.00 sampai 22.00 dan tidak membedakan arah.")
