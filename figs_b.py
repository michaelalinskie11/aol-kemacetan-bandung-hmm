"""Grafik untuk laporan (hitam putih). Jalankan setelah eksperimen_b.py."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

plt.rcParams["font.family"] = "DejaVu Sans"
INK, GREY = "#111111", "#555555"
H = json.load(open("hasil_b.json"))
KELAS = ["Lancar", "Padat Merayap", "Macet Total"]


def simpan(nama):
    plt.savefig(f"fig/{nama}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


# 1. Alur kerja -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 48)
langkah = [("Data A (2.400 baris)", "tahap proposal, tidak berurutan"),
           ("Data B (4.216 baris)", "sintetis, berurutan per jam"),
           ("Pra-pemrosesan", "kecepatan S1-S5, split per hari"),
           ("HMM dan RF", "hitung frekuensi / GridSearch"),
           ("Evaluasi", "akurasi, Macro F1, recall, fairness"),
           ("MVP Streamlit", "kondisi kini + 1 jam ke depan")]
w, gx = 28, 6
for i, (a, b) in enumerate(langkah):
    r, c = divmod(i, 3); x = 2 + c * (w + gx); y0 = 28 - r * 23
    ax.add_patch(FancyBboxPatch((x, y0), w, 14, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec="#222222", lw=2))
    ax.text(x + 2.2, y0 + 10, f"{i+1}", ha="center", va="center", fontsize=9, color="white", fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.3", fc="#222222", ec="#222222"))
    ax.text(x + w / 2 + 2, y0 + 9.5, a, ha="center", va="center", fontsize=9.6, color=INK, fontweight="bold")
    ax.text(x + w / 2, y0 + 4, b, ha="center", va="center", fontsize=7.8, color=GREY)
    if c < 2:
        ax.add_patch(FancyArrowPatch((x + w + .6, y0 + 7), (x + w + gx - .6, y0 + 7), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4))
ax.add_patch(FancyArrowPatch((2 + 2 * (w + gx) + w / 2, 28), (2 + w / 2, 19.3), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4))
simpan("g1_alur")

# 2. Struktur HMM -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
jam = ["16.00", "17.00", "18.00", "19.00"]; st = ["Padat\nMerayap", "Macet\nTotal", "Macet\nTotal", "Padat\nMerayap"]; ob = ["S4", "S5", "S4", "S3"]
for i in range(4):
    x = 24 + i * 22
    ax.add_patch(Circle((x, 27), 6.2, fc="#DDDDDD", ec="#222222", lw=1.6))
    ax.text(x, 27, st[i], ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(FancyBboxPatch((x - 4.5, 3), 9, 7, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec="#222222", lw=1.4))
    ax.text(x, 6.5, ob[i], ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(x, 36.5, jam[i], ha="center", fontsize=8.5, color=GREY)
    ax.add_patch(FancyArrowPatch((x, 20.6), (x, 10.6), arrowstyle="-|>", mutation_scale=10, color=GREY, lw=1.2, ls="--"))
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + 6.4, 27), (x + 22 - 6.4, 27), arrowstyle="-|>", mutation_scale=12, color="#222222", lw=1.6))
        ax.text(x + 11, 29.3, "A (transisi)", ha="center", fontsize=7, color=GREY)
ax.text(1, 27, "Tersembunyi\n(kelas)", fontsize=7.5, va="center", color=INK)
ax.text(1, 6.5, "Teramati\n(kecepatan)", fontsize=7.5, va="center", color=INK)
ax.text(26, 15.5, "B (emisi)", fontsize=7, color=GREY)
simpan("g2_hmm")

# 3. Contoh satu hari -------------------------------------------------------
c = H["ekstra"]["contoh"]
jam_t = np.arange(6, 23)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
a1.step(jam_t, c["state"], where="mid", color="#222222", lw=2.2, label="Kelas sebenarnya")
a1.plot(jam_t[1:], c["pred_depan"], "o", ms=7, mfc="white", mec="#222222", mew=1.5, label="Prediksi HMM 1 jam sebelumnya")
a1.set_yticks([0, 1, 2]); a1.set_yticklabels(KELAS, fontsize=8); a1.set_ylim(-0.5, 2.5)
a1.legend(fontsize=7.5, frameon=False, loc="upper left"); a1.grid(axis="y", color="#DDDDDD")
a2.bar(jam_t[1:], np.array(c["p_macet_depan"]) * 100, color="#888888", edgecolor="#222222", width=0.7)
a2.axhline(50, color=GREY, ls="--", lw=1); a2.set_ylabel("P(Macet Total)\n(%)", fontsize=8); a2.set_ylim(0, 100)
a2.set_xticks(jam_t); a2.tick_params(labelsize=7.5); a2.set_xlabel("Jam", fontsize=8)
for a in (a1, a2):
    for s in ("top", "right"): a.spines[s].set_visible(False)
a1.set_title(f"{c['koridor']}, hari ke-{c['hari']} (data uji)", fontsize=9, loc="left", color=INK)
plt.tight_layout(); simpan("g3_contoh")

# 4. Perbandingan model Tugas 2 (rata-rata 5 seed) --------------------------
S = H["stabilitas_5_seed"]["T2"]
nama = ["Baseline kelas mayoritas", "Persistensi (aturan kecepatan jam ini)", "HMM homogen",
        "RF konteks saja", "RF konteks + kecepatan", "HMM per jam"]
label = ["Kelas mayoritas", "Persistensi", "HMM homogen", "RF konteks saja", "RF + kecepatan", "HMM per jam"]
m = [S[k]["rata"][0] * 100 for k in nama]; sd = [S[k]["sd"][0] * 100 for k in nama]
fig, ax = plt.subplots(figsize=(8, 3.8))
warna = ["#DDDDDD", "#DDDDDD", "#BBBBBB", "#888888", "#888888", "#333333"]
b = ax.barh(label, m, xerr=sd, color=warna, edgecolor="#111111", capsize=3)
for r, v, sd_i in zip(b, m, sd):
    ax.text(v + sd_i + 1.5, r.get_y() + r.get_height() / 2, f"{v:.1f}%".replace(".", ","), va="center", fontsize=8.5, color=INK)
for x, t in [(65, "65"), (75, "75"), (85, "85")]:
    ax.axvline(x, color=GREY, ls=":", lw=1)
ax.set_xlim(0, 100); ax.set_xlabel("Akurasi pada data uji, rata-rata 5 seed (%), garis = simpangan baku", fontsize=8)
ax.tick_params(labelsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); simpan("g4_banding")

# 5. Confusion matrix HMM Tugas 2 --------------------------------------------
cm = np.array(H["ekstra"]["confusion_T2_hmm"])
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.25)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                color="white" if cm[i, j] > cm.max() * 0.6 else INK, fontweight="bold")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(KELAS, fontsize=8); ax.set_yticklabels(KELAS, fontsize=8)
ax.set_xlabel("Prediksi", fontsize=9); ax.set_ylabel("Sebenarnya", fontsize=9)
plt.tight_layout(); simpan("g5_confusion")
print("ok")
