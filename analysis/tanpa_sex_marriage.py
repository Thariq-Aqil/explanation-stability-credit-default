"""Uji tambahan: apakah kesimpulan tetap sama bila SEX dan MARRIAGE tidak dipakai model?

Alasan: di AS, jenis kelamin dan status nikah tidak boleh menjadi dasar keputusan kredit. Skrip ini mengulang
latih ulang dari stabilitas_alasan.py tanpa dua prediktor itu (21 prediktor), dengan split, sampel bootstrap, dan
hyperparameter yang sama. Threshold dihitung ulang. Setelah itu kedua versi dibandingkan.

Pakai (jalankan stabilitas_alasan.py lebih dulu):
    python analysis/tanpa_sex_marriage.py 42                 # split utama, 30 latih ulang
    B=10 python analysis/tanpa_sex_marriage.py 43 44 45 46   # empat split lain, 10 latih ulang
    python analysis/tanpa_sex_marriage.py ringkas            # tabel
Hasil per latih ulang disimpan ke analysis/hasil_tanpa/. Menulis tabel/tanpa_sex_marriage.csv (per split) dan
tabel/alasan_demografi.csv (seberapa sering SEX, MARRIAGE, dan AGE menjadi alasan pada model lengkap).
"""
import os
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import stabilitas_alasan as S

SINI = Path(__file__).resolve().parent
LENGKAP = Path(os.environ.get("HASIL_DIR", SINI / "hasil"))
TANPA = Path(os.environ.get("HASIL_TANPA", SINI / "hasil_tanpa"))
BUANG = ["SEX", "MARRIAGE"]
MODEL = ["rf", "ebm", "xgb", "xgb1", "lr", "lr_l1"]


def tugas(a):
    S.CAT, S.PFI_SPLITS, S.OUT = [c for c in ("SEX", "EDUCATION", "MARRIAGE") if c not in BUANG], set(), TANPA
    S.tugas(a)


def latih(seeds):
    TANPA.mkdir(exist_ok=True)
    kerja = [(s, m, b) for s in seeds for m in MODEL for b in range(-1, S.B)]
    kerja = [k for k in kerja if not (TANPA / f"{k[0]}_{k[1]}_{k[2]}.npz").exists()]
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for n, _ in enumerate(p.imap_unordered(tugas, kerja), 1):
            if n % 10 == 0 or n == len(kerja):
                print(f"{n}/{len(kerja)} selesai, {time.time() - t0:.0f}s", flush=True)


def muat(folder, s, m, kolom):
    F = [np.load(f) for b in range(30) if (f := folder / f"{s}_{m}_{b}.npz").exists()]
    A = np.stack([f["A"] for f in F]).astype(float)[:, :, kolom]
    skor = np.stack([f["skor"] for f in F])
    return A - A.mean(1, keepdims=True), skor, skor >= float(np.load(folder / f"{s}_{m}_-1.npz")["thr"])


def ringkas():
    from sklearn.metrics import roc_auc_score

    from bandingkan_tingkat import empat_teratas, w_nasabah
    from ringkas_alasan import T, W, alasan, banding

    semua = np.arange(23)
    sisa = np.array([i for i, v in enumerate(S.VARS) if v not in BUANG])
    baris, demo = [], []
    for s in range(42, 47):
        y = S.split(s)[3].iloc[:S.N_REF].to_numpy()
        for m in MODEL:
            for versi, folder, kolom in (("lengkap", LENGKAP, semua), ("tanpa", TANPA, sisa)):
                C, skor, D = muat(folder, s, m, kolom)
                P = list(combinations(range(len(C)), 2))
                g4, n4, sering = empat_teratas(np.abs(C).mean(1)), empat_teratas(np.abs(C)), D.mean(0) >= .5
                h = banding(C, D, 4)
                baris.append({
                    "split": s, "model": m, "versi": versi, "B": len(C),
                    "auc_ref": np.mean([roc_auc_score(y, r) for r in skor]),
                    "W_global": W(np.abs(C).mean(1)), "W_nasabah": w_nasabah(np.abs(C[:, sering]).transpose(1, 0, 2)).mean(),
                    "empat_global": np.mean([(g4[i] == g4[j]).all() for i, j in P]),
                    "empat_nasabah": np.mean([(n4[i] == n4[j]).all(1)[D[i] & D[j]].mean() for i, j in P]),
                    "keputusan_berubah": h[0], "alasan1_sama": h[1], "top4_identik": h[2],
                })
                if versi == "lengkap":
                    M, t1 = alasan(C, 4)
                    X = pd.DataFrame(M[D], columns=S.VARS)
                    demo.append({"split": s, "model": m, **{v: X[v].mean() for v in ("SEX", "MARRIAGE", "AGE")},
                                 "SEX_atau_MARRIAGE": X[BUANG].any(axis=1).mean(),
                                 "alasan_pertama_SEX_MARRIAGE": np.isin(t1[D], [S.IDX[v] for v in BUANG]).mean()})
    a, b = pd.DataFrame(baris).round(4), pd.DataFrame(demo).round(4)
    a.to_csv(T / "tanpa_sex_marriage.csv", index=False)
    b.to_csv(T / "alasan_demografi.csv", index=False)
    print(a.groupby(["model", "versi"], sort=False).mean(numeric_only=True).drop(columns=["split", "B"]).round(3).to_string())
    print(b.groupby("model", sort=False).mean(numeric_only=True).drop(columns="split").round(3).to_string())


if __name__ == "__main__":
    ringkas() if sys.argv[1:] == ["ringkas"] else latih([int(s) for s in sys.argv[1:]] or [42])
