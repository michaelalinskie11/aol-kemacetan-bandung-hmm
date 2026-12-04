"""Pembangkit Data B: data lalu lintas SINTETIS yang berurutan per jam.

Data ini bukan data lapangan. Semua angka di bawah adalah asumsi tim dan
ditulis terbuka di laporan (Bab 7). Tujuannya menyediakan urutan waktu
(jam 06 sampai 22, per hari, per koridor) yang dibutuhkan Hidden Markov Model.

Cara jalan:
    python gen_data_b.py
Keluaran: data_b_sekuensial.csv (4 koridor x 62 hari x 17 jam = 4.216 baris)
"""
import numpy as np
import pandas as pd

SEED = 2026
N_HARI = 62
JAM = list(range(6, 23))
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

# Kapasitas (SMP/jam) sama dengan Data A; kecepatan arus bebas (km/jam) dan
# pengali permintaan hari kerja / akhir pekan adalah asumsi tim.
KORIDOR = {
    "Jl. Dr. Djunjunan (Pasteur)": dict(kap=4200, vf=50, wd=1.00, we=1.10),
    "Jl. Soekarno-Hatta":          dict(kap=5500, vf=55, wd=1.00, we=0.90),
    "Jl. Ir. H. Djuanda (Dago)":   dict(kap=3200, vf=40, wd=0.95, we=1.10),
    "Jl. Setiabudi":               dict(kap=2800, vf=40, wd=0.95, we=1.10),
}

# Permintaan sebagai proporsi kapasitas, jam 06 sampai 22
PROFIL_WEEKDAY = [0.55, 0.85, 0.90, 0.75, 0.65, 0.68, 0.72, 0.70, 0.68,
                  0.75, 0.88, 0.95, 0.92, 0.80, 0.65, 0.52, 0.40]
PROFIL_WEEKEND = [0.35, 0.45, 0.55, 0.65, 0.75, 0.82, 0.85, 0.85, 0.84,
                  0.85, 0.88, 0.90, 0.88, 0.85, 0.75, 0.60, 0.45]

CUACA = ["Cerah", "Mendung", "Hujan Ringan", "Hujan Lebat"]
CUACA_AWAL = [0.60, 0.30, 0.08, 0.02]
# Peluang perubahan cuaca dari jam ke jam; sore hari lebih sering hujan
TRANSISI_CUACA_PAGI = np.array([[.85, .12, .03, .00],
                                [.25, .65, .09, .01],
                                [.15, .35, .45, .05],
                                [.05, .25, .40, .30]])
TRANSISI_CUACA_SORE = np.array([[.75, .18, .06, .01],
                                [.12, .60, .22, .06],
                                [.05, .20, .55, .20],
                                [.02, .10, .38, .50]])
KAPASITAS_CUACA = {"Cerah": 1.00, "Mendung": 1.00, "Hujan Ringan": 0.92, "Hujan Lebat": 0.82}
PERMINTAAN_CUACA = {"Cerah": 1.00, "Mendung": 1.00, "Hujan Ringan": 1.00, "Hujan Lebat": 0.97}
KECEPATAN_CUACA = {"Cerah": 1.00, "Mendung": 1.00, "Hujan Ringan": 0.93, "Hujan Lebat": 0.85}

P_KEJADIAN = 0.015          # peluang kejadian (mogok, kecelakaan, perbaikan) mulai pada satu jam
KAPASITAS_KEJADIAN = 0.75   # kapasitas tersisa selama kejadian
GALAT_KECEPATAN = 0.15      # simpangan baku relatif galat pengukuran kecepatan

AMBANG_PADAT, AMBANG_MACET = 0.75, 0.95


def kelas_dari_vc(vc):
    if vc < AMBANG_PADAT:
        return "Lancar"
    if vc < AMBANG_MACET:
        return "Padat Merayap"
    return "Macet Total"


def bangkitkan(seed=SEED):
    rng = np.random.default_rng(seed)
    baris = []
    for hari in range(N_HARI):
        nama = NAMA_HARI[hari % 7]
        weekend = int(nama in ("Sabtu", "Minggu"))
        profil = PROFIL_WEEKEND if weekend else PROFIL_WEEKDAY

        # Cuaca berlaku untuk seluruh kota pada jam yang sama
        cuaca = [rng.choice(4, p=CUACA_AWAL)]
        for jam in JAM[1:]:
            T = TRANSISI_CUACA_SORE if jam >= 13 else TRANSISI_CUACA_PAGI
            cuaca.append(rng.choice(4, p=T[cuaca[-1]]))

        for nama_k, k in KORIDOR.items():
            pengali_hari = rng.lognormal(0.0, 0.06)
            galat_jam, sisa_kejadian = 0.0, 0
            for i, jam in enumerate(JAM):
                c = CUACA[cuaca[i]]
                galat_jam = 0.6 * galat_jam + rng.normal(0, 0.05)
                if sisa_kejadian == 0 and rng.random() < P_KEJADIAN:
                    sisa_kejadian = int(rng.integers(1, 4))
                kejadian = int(sisa_kejadian > 0)
                sisa_kejadian = max(0, sisa_kejadian - 1)

                pengali_k = k["we"] if weekend else k["wd"]
                volume = k["kap"] * profil[i] * pengali_k * pengali_hari * (1 + galat_jam) * PERMINTAAN_CUACA[c]
                kap_efektif = k["kap"] * KAPASITAS_CUACA[c] * (KAPASITAS_KEJADIAN if kejadian else 1.0)
                vc = volume / kap_efektif

                v_sebenarnya = k["vf"] * KECEPATAN_CUACA[c] / (1 + 1.5 * vc ** 4)
                v_teramati = max(3.0, v_sebenarnya * (1 + rng.normal(0, GALAT_KECEPATAN)))

                baris.append(dict(
                    hari_ke=hari + 1, nama_hari=nama, is_weekend=weekend,
                    corridor_name=nama_k, hour_of_day=jam, weather_condition=c,
                    kejadian=kejadian, road_capacity_smp=k["kap"],
                    effective_capacity_smp=round(kap_efektif),
                    traffic_volume_smp=round(volume), vc_ratio=round(vc, 3),
                    free_flow_speed_kmh=k["vf"], observed_speed_kmh=round(v_teramati, 1),
                    congestion_level=kelas_dari_vc(vc),
                ))
    return pd.DataFrame(baris)


if __name__ == "__main__":
    df = bangkitkan()
    df.to_csv("data_b_sekuensial.csv", index=False)
    print(df.shape)
    print(df.congestion_level.value_counts())
