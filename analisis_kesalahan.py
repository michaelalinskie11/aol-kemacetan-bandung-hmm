"""Analisis kasus Macet Total yang diprediksi Padat Merayap pada Tugas 2 (seed 2026).
Dipakai untuk paragraf ketiga Bab 11 laporan."""
import pandas as pd
from eksperimen_b import siapkan, urutan_dari, SEED_UTAMA
from gen_data_b import bangkitkan
from hmm_model import HMMSupervised

URUT_CUACA = ["Cerah", "Mendung", "Hujan Ringan", "Hujan Lebat"]
df = siapkan(bangkitkan(SEED_UTAMA))
lat, uji = df[df.latih], df[~df.latih]
model = HMMSupervised().fit(urutan_dari(lat))
baris = []
for u in urutan_dari(uji):
    pred = model.prediksi_berikutnya(u["obs"], u["weekend"]).argmax(1)
    for t, p in enumerate(pred):
        a, b = u["index"][t], u["index"][t + 1]
        baris.append(dict(sebenarnya=df.state[b], prediksi=p, sebelumnya=df.state[a],
                          cuaca_memburuk=URUT_CUACA.index(df.weather_condition[b]) > URUT_CUACA.index(df.weather_condition[a]),
                          kejadian_mulai=bool(df.kejadian[b] == 1 and df.kejadian[a] == 0)))
r = pd.DataFrame(baris)
for nama, g in [("terlewat (Macet -> Padat)", r[(r.sebenarnya == 2) & (r.prediksi == 1)]),
                ("tepat (Macet -> Macet)", r[(r.sebenarnya == 2) & (r.prediksi == 2)])]:
    print(f"{nama}: n={len(g)}, awal kemacetan={(g.sebelumnya != 2).mean():.0%}, "
          f"cuaca memburuk={g.cuaca_memburuk.mean():.0%}, kejadian mulai={g.kejadian_mulai.mean():.0%}")
