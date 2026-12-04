"""Hidden Markov Model diskret yang dilatih secara supervised.

Keadaan tersembunyi : kelas kemacetan (Lancar, Padat Merayap, Macet Total)
Pengamatan          : kategori kecepatan teramati (S1 sampai S5)

Karena kelas pada data latih diketahui, parameter ditaksir dengan menghitung
frekuensi (maximum likelihood) ditambah Laplace smoothing, tanpa Baum-Welch.

Dua varian:
- homogen=True  : satu matriks transisi A untuk semua jam.
- homogen=False : matriks transisi A berbeda untuk tiap pasangan jam (h -> h+1)
                  dan tiap jenis hari (weekday / weekend).
"""
import numpy as np

KELAS = ["Lancar", "Padat Merayap", "Macet Total"]
SIMBOL = ["S1", "S2", "S3", "S4", "S5"]
# rasio kecepatan teramati / kecepatan arus bebas
BATAS_RASIO = [0.85, 0.70, 0.55, 0.40]


def kategori_kecepatan(rasio):
    """S1 (>= 0,85) paling lancar sampai S5 (< 0,40) paling lambat.
    Mengembalikan indeks 0..4."""
    for i, b in enumerate(BATAS_RASIO):
        if rasio >= b:
            return i
    return len(BATAS_RASIO)


class HMMSupervised:
    def __init__(self, homogen=False, alpha=1.0, jam_awal=6, jam_akhir=22):
        self.homogen = homogen
        self.alpha = alpha
        self.jam_awal, self.jam_akhir = jam_awal, jam_akhir
        self.K, self.M = len(KELAS), len(SIMBOL)

    # ------------------------------------------------------------ pelatihan
    def fit(self, urutan):
        """urutan: list of dict dengan kunci 'obs' (indeks simbol),
        'state' (indeks kelas), dan 'weekend' (0/1).
        Satu urutan = satu hari pada satu koridor, jam 06 sampai 22."""
        K, M, a = self.K, self.M, self.alpha
        n_jam = self.jam_akhir - self.jam_awal + 1
        hit_pi = np.full((2, K), a)
        hit_B = np.full((K, M), a)
        if self.homogen:
            hit_A = np.full((K, K), a)
        else:
            hit_A = np.full((2, n_jam - 1, K, K), a)
        for u in urutan:
            s, o, w = u["state"], u["obs"], u["weekend"]
            hit_pi[w, s[0]] += 1
            for t in range(len(s)):
                hit_B[s[t], o[t]] += 1
            for t in range(len(s) - 1):
                if self.homogen:
                    hit_A[s[t], s[t + 1]] += 1
                else:
                    hit_A[w, t, s[t], s[t + 1]] += 1
        self.pi = hit_pi / hit_pi.sum(axis=1, keepdims=True)
        self.B = hit_B / hit_B.sum(axis=1, keepdims=True)
        self.A = hit_A / hit_A.sum(axis=-1, keepdims=True)
        return self

    def _A(self, weekend, t):
        return self.A if self.homogen else self.A[weekend, t]

    def _pi(self, weekend):
        return self.pi[weekend]

    # ------------------------------------------------------------ inferensi
    def filter(self, obs, weekend):
        """Algoritma Forward yang dinormalisasi: P(s_t | o_1..o_t) untuk setiap t."""
        T = len(obs)
        alfa = np.zeros((T, self.K))
        a = self._pi(weekend) * self.B[:, obs[0]]
        alfa[0] = a / a.sum()
        for t in range(1, T):
            a = (alfa[t - 1] @ self._A(weekend, t - 1)) * self.B[:, obs[t]]
            alfa[t] = a / a.sum()
        return alfa

    def prediksi_berikutnya(self, obs, weekend):
        """P(s_{t+1} | o_1..o_t) untuk t = 0..T-2 (prediksi satu jam ke depan)."""
        alfa = self.filter(obs, weekend)
        return np.array([alfa[t] @ self._A(weekend, t) for t in range(len(obs) - 1)])

    def viterbi(self, obs, weekend):
        """Urutan kelas paling mungkin untuk seluruh hari.
        Dipakai untuk analisis, bukan real-time."""
        T, K = len(obs), self.K
        logB = np.log(self.B)
        delta = np.log(self._pi(weekend)) + logB[:, obs[0]]
        jejak = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            skor = delta[:, None] + np.log(self._A(weekend, t - 1))
            jejak[t] = skor.argmax(axis=0)
            delta = skor.max(axis=0) + logB[:, obs[t]]
        jalur = [int(delta.argmax())]
        for t in range(T - 1, 0, -1):
            jalur.append(int(jejak[t, jalur[-1]]))
        return jalur[::-1]
