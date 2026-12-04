"""Eksperimen utama: HMM vs Random Forest pada Data B (urutan per jam).

Tugas 1: mengenali kelas kemacetan SAAT INI dari kecepatan teramati sampai jam itu.
Tugas 2: memprediksi kelas kemacetan SATU JAM KE DEPAN.

Pembagian data menurut hari: hari 1-50 untuk latih, hari 51-62 untuk uji,
supaya urutan dalam satu hari tidak terpecah dan model tidak melihat masa depan.

Cara jalan:
    python gen_data_b.py
    python eksperimen_b.py
Keluaran: hasil_b.json, model_hmm.json, model_rf_b.joblib, dan grafik di folder fig/
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gen_data_b import bangkitkan
from hmm_model import KELAS, HMMSupervised, kategori_kecepatan

HARI_LATIH_TERAKHIR = 50
SEED_UTAMA = 2026
SEED_ULANG = [2026, 11, 22, 33, 44]
IDX = {k: i for i, k in enumerate(KELAS)}


# ---------------------------------------------------------------- persiapan
def siapkan(df):
    df = df.sort_values(["corridor_name", "hari_ke", "hour_of_day"]).reset_index(drop=True)
    df["obs"] = [kategori_kecepatan(v / f) for v, f in zip(df.observed_speed_kmh, df.free_flow_speed_kmh)]
    df["state"] = df.congestion_level.map(IDX)
    g = df.groupby(["corridor_name", "hari_ke"])
    df["obs_lalu"] = g.obs.shift(1).fillna(-1).astype(int)        # -1 = belum ada jam sebelumnya
    df["state_berikut"] = g.state.shift(-1)
    df["jam_berikut"] = df.hour_of_day + 1
    df["latih"] = df.hari_ke <= HARI_LATIH_TERAKHIR
    return df


def urutan_dari(df):
    out = []
    for (kor, hari), u in df.groupby(["corridor_name", "hari_ke"], sort=False):
        out.append(dict(koridor=kor, hari=hari, weekend=int(u.is_weekend.iloc[0]),
                        obs=u.obs.to_numpy(), state=u.state.to_numpy(), index=u.index.to_numpy()))
    return out


def metrik(y, p):
    return dict(akurasi=round(float(accuracy_score(y, p)), 4),
                macro_f1=round(float(f1_score(y, p, average="macro")), 4),
                recall_macet=round(float(recall_score(y, p, labels=[2], average=None)[0]), 4))


def rf_tuned(X, y, grup, kat, num, seed):
    pra = ColumnTransformer([("kat", OneHotEncoder(handle_unknown="ignore"), kat), ("num", "passthrough", num)])
    pipa = Pipeline([("pra", pra), ("model", RandomForestClassifier(random_state=seed, n_jobs=-1))])
    grid = {"model__n_estimators": [200, 400], "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 5, 10]}
    gs = GridSearchCV(pipa, grid, cv=GroupKFold(5), scoring="f1_macro", n_jobs=-1)
    gs.fit(X, y, groups=grup)
    return gs


# ---------------------------------------------------------------- satu putaran
def jalankan(seed_data, detail=False):
    df = siapkan(bangkitkan(seed_data))
    lat, uji = df[df.latih], df[~df.latih]
    u_lat, u_uji = urutan_dari(lat), urutan_dari(uji)
    hasil, pred = {}, {}

    hmm_h = HMMSupervised(homogen=True).fit(u_lat)
    hmm_t = HMMSupervised(homogen=False).fit(u_lat)

    # ---------- Tugas 1: kondisi saat ini
    y1 = uji.state.to_numpy()
    mayor = int(lat.state.mode()[0])
    peta = lat.groupby("obs").state.agg(lambda s: s.mode()[0]).to_dict()   # aturan: kategori kecepatan -> kelas tersering
    p_aturan = uji.obs.map(peta).to_numpy()

    def hmm_saat_ini(model, viterbi=False):
        p = pd.Series(index=uji.index, dtype=float)
        for u in u_uji:
            jalur = model.viterbi(u["obs"], u["weekend"]) if viterbi else model.filter(u["obs"], u["weekend"]).argmax(1)
            p.loc[u["index"]] = jalur
        return p.to_numpy().astype(int)

    kat = ["corridor_name", "weather_condition"]
    f1_ctx, f1_obs = ["hour_of_day", "is_weekend"], ["hour_of_day", "is_weekend", "obs", "obs_lalu"]
    gs_ctx1 = rf_tuned(lat[kat + f1_ctx], lat.state, lat.hari_ke, kat, f1_ctx, seed_data)
    gs_rf1 = rf_tuned(lat[kat + f1_obs], lat.state, lat.hari_ke, kat, f1_obs, seed_data)

    pred["T1"] = {
        "Baseline kelas mayoritas": np.full(len(y1), mayor),
        "Aturan kategori kecepatan": p_aturan,
        "RF konteks saja": gs_ctx1.predict(uji[kat + f1_ctx]),
        "RF konteks + kecepatan": gs_rf1.predict(uji[kat + f1_obs]),
        "HMM homogen (Forward)": hmm_saat_ini(hmm_h),
        "HMM per jam (Forward)": hmm_saat_ini(hmm_t),
        "HMM per jam (Viterbi, offline)": hmm_saat_ini(hmm_t, viterbi=True),
    }
    hasil["T1"] = {k: metrik(y1, v) for k, v in pred["T1"].items()}

    # ---------- Tugas 2: satu jam ke depan (target jam 07 sampai 22)
    lat2, uji2 = lat.dropna(subset=["state_berikut"]), uji.dropna(subset=["state_berikut"])
    y2 = uji2.state_berikut.astype(int).to_numpy()
    f2_ctx = ["jam_berikut", "is_weekend"]
    f2_obs = ["jam_berikut", "is_weekend", "obs", "obs_lalu"]
    gs_ctx2 = rf_tuned(lat2[kat + f2_ctx], lat2.state_berikut.astype(int), lat2.hari_ke, kat, f2_ctx, seed_data)
    gs_rf2 = rf_tuned(lat2[kat + f2_obs], lat2.state_berikut.astype(int), lat2.hari_ke, kat, f2_obs, seed_data)

    def hmm_depan(model):
        prob = pd.DataFrame(index=uji2.index, columns=range(3), dtype=float)
        for u in u_uji:
            prob.loc[u["index"][:-1]] = model.prediksi_berikutnya(u["obs"], u["weekend"])
        return prob.to_numpy()

    prob_h, prob_t = hmm_depan(hmm_h), hmm_depan(hmm_t)
    prob_rf = gs_rf2.predict_proba(uji2[kat + f2_obs])
    pred["T2"] = {
        "Baseline kelas mayoritas": np.full(len(y2), int(lat2.state_berikut.mode()[0])),
        "Persistensi (aturan kecepatan jam ini)": uji2.obs.map(peta).to_numpy(),
        "RF konteks saja": gs_ctx2.predict(uji2[kat + f2_ctx]),
        "RF konteks + kecepatan": prob_rf.argmax(1),
        "HMM homogen": prob_h.argmax(1),
        "HMM per jam": prob_t.argmax(1),
    }
    hasil["T2"] = {k: metrik(y2, v) for k, v in pred["T2"].items()}

    if not detail:
        return hasil

    # ---------- analisis tambahan untuk seed utama
    ekstra = {"jumlah": dict(baris=int(len(df)), latih=int(len(lat)), uji=int(len(uji)),
                             urutan_latih=len(u_lat), urutan_uji=len(u_uji), target_T2_uji=int(len(y2)),
                             hari_weekend=int(df.drop_duplicates("hari_ke").is_weekend.sum())),
              "distribusi_kelas": df.congestion_level.value_counts().to_dict(),
              "distribusi_cuaca": df.weather_condition.value_counts().to_dict(),
              "proporsi_kejadian": round(float(df.kejadian.mean()), 4),
              "rf_param_T2": {k: (None if v is None else int(v)) for k, v in gs_rf2.best_params_.items()},
              "rf_cv_f1_T2": round(float(gs_rf2.best_score_), 4),
              "peta_aturan": {f"S{k+1}": KELAS[v] for k, v in peta.items()}}
    p_hmm, p_rf = pred["T2"]["HMM per jam"], pred["T2"]["RF konteks + kecepatan"]
    ekstra["confusion_T2_hmm"] = confusion_matrix(y2, p_hmm, labels=[0, 1, 2]).tolist()
    ekstra["confusion_T2_rf"] = confusion_matrix(y2, p_rf, labels=[0, 1, 2]).tolist()
    ekstra["confusion_T1_hmm"] = confusion_matrix(y1, pred["T1"]["HMM per jam (Forward)"], labels=[0, 1, 2]).tolist()

    # Fairness: akurasi per kelompok pada Tugas 2
    grup = {}
    for kolom in ["corridor_name", "is_weekend", "weather_condition"]:
        grup[kolom] = {}
        for nilai, idx in uji2.groupby(kolom).groups.items():
            m = uji2.index.isin(idx)
            grup[kolom][str(nilai)] = dict(n=int(m.sum()),
                                           hmm=round(float(accuracy_score(y2[m], p_hmm[m])), 4),
                                           rf=round(float(accuracy_score(y2[m], p_rf[m])), 4))
    ekstra["fairness_T2"] = grup

    # Peringatan ketidakpastian: ambang 0,50 pada probabilitas tertinggi HMM
    pmax = prob_t.max(1)
    rendah = pmax < 0.50
    ekstra["ambang_050"] = dict(proporsi_rendah=round(float(rendah.mean()), 4),
                               akurasi_rendah=round(float((p_hmm[rendah] == y2[rendah]).mean()), 4) if rendah.any() else None,
                               akurasi_yakin=round(float((p_hmm[~rendah] == y2[~rendah]).mean()), 4))
    # Kesalahan paling berbahaya: Macet Total diprediksi Lancar
    ekstra["macet_jadi_lancar"] = dict(hmm=int(((y2 == 2) & (p_hmm == 0)).sum()),
                                       rf=int(((y2 == 2) & (p_rf == 0)).sum()), total_macet=int((y2 == 2).sum()))

    # Bootstrap per urutan (koridor-hari) untuk selisih akurasi HMM per jam - RF
    rng = np.random.default_rng(0)
    kunci = (uji2.corridor_name + "|" + uji2.hari_ke.astype(str)).to_numpy()
    unik = np.unique(kunci)
    benar_h, benar_r = (p_hmm == y2).astype(float), (p_rf == y2).astype(float)
    per_u = {k: (benar_h[kunci == k].sum(), benar_r[kunci == k].sum(), (kunci == k).sum()) for k in unik}
    sel = []
    for _ in range(2000):
        pilih = rng.choice(unik, len(unik))
        h = sum(per_u[k][0] for k in pilih); r = sum(per_u[k][1] for k in pilih); n = sum(per_u[k][2] for k in pilih)
        sel.append((h - r) / n)
    ekstra["bootstrap_selisih_T2"] = dict(rata=round(float(np.mean(sel)), 4),
                                           ci95=[round(float(np.percentile(sel, 2.5)), 4), round(float(np.percentile(sel, 97.5)), 4)])

    # Parameter HMM untuk laporan dan aplikasi
    model_json = dict(kelas=KELAS, simbol=["S1", "S2", "S3", "S4", "S5"],
                      pi=hmm_t.pi.round(4).tolist(), B=hmm_t.B.round(4).tolist(),
                      A_per_jam=hmm_t.A.round(4).tolist(), A_homogen=hmm_h.A.round(4).tolist())
    with open("model_hmm.json", "w", encoding="utf-8") as f:
        json.dump(model_json, f, ensure_ascii=False)
    joblib.dump(gs_rf2.best_estimator_, "model_rf_b.joblib")

    # Contoh satu urutan uji untuk grafik
    contoh = [u for u in u_uji if u["koridor"].startswith("Jl. Dr.") and u["weekend"] == 0][0]
    pr = hmm_t.prediksi_berikutnya(contoh["obs"], 0)
    ekstra["contoh"] = dict(koridor=contoh["koridor"], hari=int(contoh["hari"]),
                            state=contoh["state"].tolist(), obs=contoh["obs"].tolist(),
                            pred_depan=pr.argmax(1).tolist(), p_macet_depan=pr[:, 2].round(3).tolist(),
                            filter=hmm_t.filter(contoh["obs"], 0).argmax(1).tolist())
    return hasil, ekstra


if __name__ == "__main__":
    os.makedirs("fig", exist_ok=True)
    utama, ekstra = jalankan(SEED_UTAMA, detail=True)
    ulang = {s: (utama if s == SEED_UTAMA else jalankan(s)) for s in SEED_ULANG}
    stabil = {}
    for tugas in ["T1", "T2"]:
        stabil[tugas] = {}
        for model in utama[tugas]:
            nilai = np.array([[ulang[s][tugas][model][m] for m in ["akurasi", "macro_f1", "recall_macet"]] for s in SEED_ULANG])
            stabil[tugas][model] = dict(rata=nilai.mean(0).round(4).tolist(), sd=nilai.std(0, ddof=1).round(4).tolist())
    out = dict(utama=utama, ekstra=ekstra, stabilitas_5_seed=stabil)
    with open("hasil_b.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(utama, indent=1, ensure_ascii=False))
    print(json.dumps(stabil, indent=1, ensure_ascii=False))
