"""Contoh dua nasabah: alasan yang mereka terima dari 30 model yang dilatih ulang. Pakai: python analysis/contoh_nasabah.py

Hanya nasabah yang ditandai berisiko oleh KE-30 latih ulang (split 42, XGBoost). Kedua nasabah dipilih dengan aturan,
bukan dipilih bebas: bagian alasan identik dan rata-rata Jaccard-nya paling dekat dengan median semua nasabah itu.
    A  di antara nasabah yang kelompok fitur alasannya selalu sama
    B  di antara nasabah yang kelompok fitur alasannya berganti
Menulis tabel/contoh_nasabah.csv (berapa dari 30 latih ulang yang memakai tiap prediktor sebagai alasan) dan
tabel/ragam_alasan.csv (berapa himpunan empat alasan yang berbeda diterima satu nasabah, untuk semua model).
"""
from itertools import combinations

import numpy as np
import pandas as pd

from ringkas_alasan import G, T, VARS, alasan, muat

CONTOH = "xgb"


def hitung(m, s=42):
    F, thr = muat(s, m)
    A = np.stack([f["A"] for f in F]).astype(float)
    C, D = A - A.mean(1, keepdims=True), np.stack([f["skor"] for f in F]) >= thr
    n = np.where(D.all(0))[0]                    # ditandai oleh semua latih ulang
    M = alasan(C, 4)[0][:, n]
    K = np.stack([M[:, :, g].any(2) for g in G], 2)
    I = np.array([(M[i] & M[j]).sum(1) / (M[i] | M[j]).sum(1) for i, j in combinations(range(len(M)), 2)])
    himpunan = np.array([len({M[i, k].tobytes() for i in range(len(M))}) for k in range(len(n))])
    return M, n, (I == 1).mean(0), I.mean(0), himpunan, (K == K[0]).all((0, 2))


def main():
    baris, contoh = [], []
    for m in ["rf", "ebm", "xgb", "xgb1", "lr", "lr_l1"]:
        M, n, sama, jac, him, tetap = hitung(m)
        baris.append({"model": m, "nasabah": len(n), "identik_median": np.median(sama), "jaccard_median": np.median(jac),
                      "himpunan_median": np.median(him), "himpunan_q1": np.quantile(him, .25), "himpunan_q3": np.quantile(him, .75),
                      "himpunan_selalu_sama": (him == 1).mean(), "kelompok_selalu_sama": tetap.mean()})
        if m == CONTOH:
            jarak = abs(sama - np.median(sama)) / sama.std() + abs(jac - np.median(jac)) / jac.std()
            for nama, boleh in (("A", tetap), ("B", ~tetap)):
                k = int(np.argmin(np.where(boleh, jarak, np.inf))); c = M[:, k].sum(0)
                contoh += [{"nasabah": nama, "baris_referensi": n[k], "identik": round(sama[k], 4), "jaccard": round(jac[k], 4),
                            "himpunan": him[k], "prediktor": VARS[j], "latih_ulang": c[j]} for j in np.argsort(-c, kind="stable") if c[j]]
    a, b = pd.DataFrame(contoh), pd.DataFrame(baris).round(4)
    a.to_csv(T / "contoh_nasabah.csv", index=False)
    b.to_csv(T / "ragam_alasan.csv", index=False)
    print(a.to_string(index=False), b.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
