"""Selisih akurasi Tugas 2 antarkelompok untuk HMM per jam pada lima seed (Section V paper).
Letakkan di folder yang sama dengan eksperimen_b.py, lalu jalankan:
    python analisis_kelompok_5seed.py
"""
import numpy as np
import pandas as pd
from eksperimen_b import SEED_ULANG, siapkan, urutan_dari
from gen_data_b import bangkitkan
from hmm_model import HMMSupervised

BATAS = 10.0
maks, per_koridor = [], []
for seed in SEED_ULANG:
    df = siapkan(bangkitkan(seed))
    model = HMMSupervised().fit(urutan_dari(df[df.latih]))
    uji = df[~df.latih]
    target = uji.dropna(subset=["state_berikut"]).copy()
    pred = pd.Series(index=target.index, dtype=float)
    for u in urutan_dari(uji):
        pred.loc[u["index"][:-1]] = model.prediksi_berikutnya(u["obs"], u["weekend"]).argmax(1)
    target["benar"] = pred == target.state_berikut
    selisih = {}
    for kolom in ["corridor_name", "is_weekend", "weather_condition"]:
        g = target.groupby(kolom).benar.mean() * 100
        selisih[kolom] = g.max() - g.min()
        if kolom == "corridor_name":
            per_koridor.append(g)
    maks.append(max(selisih.values()))
    print(seed, {k: round(v, 2) for k, v in selisih.items()}, "memenuhi" if maks[-1] <= BATAS else "melewati batas")
print("rata-rata selisih terbesar:", round(np.mean(maks), 2))
print(pd.concat(per_koridor, axis=1).mean(axis=1).round(1))
