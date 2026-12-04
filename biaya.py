"""Keputusan berbasis biaya kesalahan (cost-sensitive) untuk Tugas 2.
Matriks biaya C[kelas sebenarnya][kelas diprediksi] ditetapkan tim sebelum melihat data uji:
melewatkan Macet Total (diprediksi Lancar) dianggap 5 kali lebih merugikan."""
import json
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from eksperimen_b import siapkan, urutan_dari, SEED_UTAMA
from gen_data_b import bangkitkan
from hmm_model import HMMSupervised

BIAYA = np.array([[0, 1, 1],
                  [1, 0, 1],
                  [5, 2, 0]])

df = siapkan(bangkitkan(SEED_UTAMA))
lat, uji = df[df.latih], df[~df.latih]
hmm = HMMSupervised(homogen=False).fit(urutan_dari(lat))
uji2 = uji.dropna(subset=["state_berikut"])
y = uji2.state_berikut.astype(int).to_numpy()
prob_h = np.zeros((len(uji2), 3))
pos = {ix: i for i, ix in enumerate(uji2.index)}
for u in urutan_dari(uji):
    p = hmm.prediksi_berikutnya(u["obs"], u["weekend"])
    for ix, row in zip(u["index"][:-1], p):
        prob_h[pos[ix]] = row
rf = joblib.load("model_rf_b.joblib")
kat = ["corridor_name", "weather_condition"]; num = ["jam_berikut", "is_weekend", "obs", "obs_lalu"]
prob_r = rf.predict_proba(uji2[kat + num])
out = {}
for nama, P in [("HMM per jam", prob_h), ("RF konteks + kecepatan", prob_r)]:
    for aturan, pred in [("argmax", P.argmax(1)), ("biaya", (P @ BIAYA).argmin(1))]:
        out[f"{nama} | {aturan}"] = dict(
            akurasi=round(accuracy_score(y, pred), 4), macro_f1=round(f1_score(y, pred, average="macro"), 4),
            recall_macet=round(recall_score(y, pred, labels=[2], average=None)[0], 4),
            macet_jadi_lancar=int(((y == 2) & (pred == 0)).sum()),
            lancar_jadi_macet=int(((y == 0) & (pred == 2)).sum()),
            total_biaya=int(BIAYA[y, pred].sum()))
json.dump(out, open("hasil_biaya.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
