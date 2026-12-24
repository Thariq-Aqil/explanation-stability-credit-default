"""Angka pendukung di bagian Hasil (split 42). Pakai: python analysis/analisis_tambahan.py

Membaca analysis/hasil/ dan menulis ke analysis/tabel/:
    pemeriksaan_model.csv  aditivitas atribusi, porsi PAY_0, dan selisih atribusi ke-4 dan ke-5 (near-ties)
    antar_model.csv        kesamaan alasan antara dua model berbeda yang dilatih pada sampel bootstrap yang sama
    auc_rata_rata.csv      ROC-AUC rata-rata K model pada 1.500 baris referensi
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import stabilitas_alasan as s
from ringkas_alasan import T, alasan, muat

MODEL = ["rf", "ebm", "xgb", "lr", "xgb1", "lr_l1"]
PAY_0 = s.IDX["PAY_0"]


def skala(m, p):
    """Skala yang dijelaskan atribusi: probabilitas untuk RF, log-odds untuk model lain."""
    return p if m == "rf" else np.log(p / (1 - p))


def periksa(m, A, C, S, thr):
    """Aditivitas, dominasi PAY_0, dan hubungan near-ties dengan alasan yang identik."""
    sisa = skala(m, S) - A.sum(2)                       # harus konstan (intersep) di setiap model
    M, pertama = alasan(C, 4)
    D = S >= thr
    urut = np.sort(C, 2)[:, :, ::-1]
    jarak = ((urut[:, :, 3] - urut[:, :, 4]) / np.maximum(urut[:, :, 0], 1e-9)).mean(0)
    identik = np.array([
        np.mean([(M[i, k] == M[j, k]).all() for i, j in combinations(np.where(D[:, k])[0], 2)])
        if D[:, k].sum() >= 20 else np.nan              # hanya nasabah yang sering ditandai berisiko
        for k in range(C.shape[1])
    ])
    ada = ~np.isnan(identik)
    bawah, atas = np.quantile(jarak[ada], [1 / 3, 2 / 3])
    return {
        "model": m,
        "maks_simpangan_aditivitas": np.abs(sisa - sisa.mean(1, keepdims=True)).max(),
        "PAY_0_peringkat_1_global": (np.abs(C).mean(1).argmax(1) == PAY_0).mean(),
        "PAY_0_alasan_pertama": (pertama[D] == PAY_0).mean(),
        "n_nasabah": int(ada.sum()),
        "rho_jarak_identik": spearmanr(jarak[ada], identik[ada]).statistic,
        "identik_jarak_sepertiga_bawah": identik[ada][jarak[ada] <= bawah].mean(),
        "identik_jarak_sepertiga_atas": identik[ada][jarak[ada] > atas].mean(),
    }


def antar_model(a, b, C, S, thr):
    v = []
    for i in range(len(C[a])):
        Ma, ta = alasan(C[a][i:i + 1], 4)
        Mb, tb = alasan(C[b][i:i + 1], 4)
        d = (S[a][i] >= thr[a]) & (S[b][i] >= thr[b])
        v.append(((ta[0] == tb[0])[d].mean(), (Ma[0] == Mb[0]).all(1)[d].mean()))
    return {"model_a": a, "model_b": b, **dict(zip(["alasan1_sama", "top4_identik"], np.mean(v, 0)))}


def auc_rata_rata(m, S, y, rng):
    Z, n = skala(m, S), len(S)
    for K in (1, 3, 5, 10, 15):
        a = []
        for _ in range(50 if K > 1 else 1):
            p = rng.permutation(n)[: n // K * K].reshape(-1, K)
            a += [roc_auc_score(y, z) for z in Z[p].mean(1)]
        yield {"model": m, "K": K, "auc_ref": np.mean(a)}


def main():
    y = s.split(42)[3].to_numpy()[: s.N_REF]
    C, S, thr, cek = {}, {}, {}, []
    for m in MODEL:
        F, thr[m] = muat(42, m)
        A = np.stack([f["A"] for f in F]).astype(float)
        S[m], C[m] = np.stack([f["skor"] for f in F]), A - A.mean(1, keepdims=True)
        cek.append(periksa(m, A, C[m], S[m], thr[m]))
    rng = np.random.default_rng(3)
    tabel = {
        "pemeriksaan_model": pd.DataFrame(cek),
        "antar_model": pd.DataFrame([antar_model(a, b, C, S, thr) for a, b in combinations(MODEL, 2)]),
        "auc_rata_rata": pd.DataFrame([r for m in MODEL for r in auc_rata_rata(m, S[m], y, rng)]),
    }
    for nama, d in tabel.items():
        d.round(6 if nama == "pemeriksaan_model" else 4).to_csv(T / f"{nama}.csv", index=False)
        print(f"\n== {nama}\n{d.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
