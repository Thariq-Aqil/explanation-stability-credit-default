"""Stabilitas global dan per nasabah dengan ukuran yang sama. Pakai: python analysis/bandingkan_tingkat.py

Kendall's W memakai 23 peringkat, sedangkan alasan nasabah hanya empat prediktor teratas, jadi keduanya tidak bisa
dibandingkan langsung. Skrip ini menghitung kedua ukuran di kedua tingkat pada model latih ulang yang sama:
    W        global: peringkat rata-rata |atribusi|; nasabah: peringkat |atribusi| tiap nasabah, lalu dirata-ratakan
    empat    bagian pasangan model dengan himpunan empat |atribusi| terbesar yang sama persis
Menulis tabel/dua_tingkat.csv (per split) dan tabel/alasan_kelompok_acak.csv (split 42).
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ringkas_alasan import G, T, W, alasan, muat

MODEL = ["rf", "ebm", "xgb", "xgb1", "lr", "lr_l1"]


def w_nasabah(V):
    """Kendall's W tiap nasabah. V: (nasabah, model, fitur), dengan koreksi ties."""
    n, m, k = V.shape
    R = rankdata(V, axis=2)
    S = ((R.sum(1) - m * (k + 1) / 2) ** 2).sum(1)
    ties = np.array([sum(((c := np.unique(r, return_counts=True)[1]) ** 3 - c).sum() for r in v) for v in V])
    return 12 * S / (m**2 * (k**3 - k) - m * ties)


def empat_teratas(V):
    """Indeks empat nilai terbesar pada sumbu terakhir, diurutkan supaya bisa dibandingkan sebagai himpunan."""
    return np.sort(np.argsort(-V, axis=-1)[..., :4], axis=-1)


def himpunan_kelompok_sama(M, D, kelompok):
    """Bagian nasabah yang empat alasannya jatuh ke himpunan kelompok fitur yang sama."""
    K = np.stack([M[:, :, g].any(2) for g in kelompok], 2)
    return np.mean([(K[i] == K[j]).all(1)[D[i] & D[j]].mean() for i, j in combinations(range(len(M)), 2)])


def main():
    rng = np.random.default_rng(0)
    acak = [np.split(rng.permutation(23), [6, 12, 18, 22]) for _ in range(200)]
    baris, kelompok = [], []
    for s in range(42, 47):
        for m in MODEL:
            F, thr = muat(s, m)
            A = np.stack([f["A"] for f in F]).astype(float)
            C, D = A - A.mean(1, keepdims=True), np.stack([f["skor"] for f in F]) >= thr
            V, P = np.abs(C).mean(1), list(combinations(range(len(F)), 2))
            g4, n4 = empat_teratas(V), empat_teratas(np.abs(C))
            sering = D.mean(0) >= .5                    # nasabah yang ditandai oleh sedikitnya setengah model
            M, _ = alasan(C, 4)
            asli = himpunan_kelompok_sama(M, D, G)
            baris.append({
                "split": s, "model": m, "B": len(F),
                "W_global": W(V), "W_nasabah": w_nasabah(np.abs(C[:, sering]).transpose(1, 0, 2)).mean(),
                "empat_global": np.mean([(g4[i] == g4[j]).all() for i, j in P]),
                "empat_nasabah": np.mean([(n4[i] == n4[j]).all(1)[D[i] & D[j]].mean() for i, j in P]),
                "alasan_kelompok_sama": asli,
            })
            if s == 42:
                r = np.array([himpunan_kelompok_sama(M, D, q) for q in acak])
                kelompok.append({"model": m, "asli": asli, "acak_median": np.median(r), "acak_p5": np.quantile(r, .05),
                                 "acak_p95": np.quantile(r, .95), "proporsi_acak>=asli": (r >= asli).mean()})
    d, k = pd.DataFrame(baris), pd.DataFrame(kelompok)
    d.round(4).to_csv(T / "dua_tingkat.csv", index=False)
    k.round(4).to_csv(T / "alasan_kelompok_acak.csv", index=False)
    rata = d.groupby("model", sort=False).mean(numeric_only=True).drop(columns=["split", "B"])
    print("Rata-rata lima split\n", rata.round(3).to_string())
    for a, b in (("W_global", "W_nasabah"), ("empat_global", "empat_nasabah")):
        print(f"{a} > {b}, banyak split per model:", (d[a] > d[b]).groupby(d.model, sort=False).sum().to_dict(), "| total", (d[a] > d[b]).sum())
    print("\nAlasan per kelompok fitur, split 42\n", k.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
