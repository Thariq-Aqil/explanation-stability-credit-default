"""Apakah alasan EBM kurang stabil hanya karena outer_bags=4? Pakai: python analysis/cek_ebm.py

Melatih ulang EBM dengan outer_bags bawaan pustaka pada 8 sampel bootstrap split 42, lalu membandingkannya
dengan model lain pada 8 sampel yang sama. Butuh analysis/hasil/ untuk split 42. Menulis tabel/cek_ebm.csv.
"""
import inspect
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier as EBM

import stabilitas_alasan as s
from ringkas_alasan import H, T, W, banding

BAGS = inspect.signature(EBM).parameters["outer_bags"].default
N = 8
FOLDER = H.parent / "hasil_ebm_bags"


def latih(b):
    f = FOLDER / f"{b}.npz"
    if f.exists():
        return
    Xf, Xr, yf, _ = s.split(42)
    i = np.random.default_rng(1042 + b).integers(0, len(Xf), len(Xf))
    p = s.buat("ebm", 42 + b).set_params(clf__outer_bags=BAGS).fit(Xf.iloc[i], yf.iloc[i])
    r = Xr.iloc[: s.N_REF]
    np.savez(f, A=s.atribusi("ebm", p, r), skor=p.predict_proba(r)[:, 1])


def main():
    FOLDER.mkdir(exist_ok=True)
    with Pool(os.cpu_count()) as P:
        P.map(latih, range(N), chunksize=1)
    baris = []
    for nama, m, file in [("EBM, outer_bags=4", "ebm", H / "42_ebm_{}.npz"), (f"EBM, outer_bags={BAGS}", "ebm", FOLDER / "{}.npz"),
                          ("RF", "rf", H / "42_rf_{}.npz"), ("XGB-1", "xgb1", H / "42_xgb1_{}.npz"), ("LR", "lr", H / "42_lr_{}.npz")]:
        F = [np.load(str(file).format(b)) for b in range(N)]
        A, S = np.stack([f["A"] for f in F]).astype(float), np.stack([f["skor"] for f in F])
        C = A - A.mean(1, keepdims=True)
        thr = float(np.load(H / f"42_{m}_-1.npz")["thr"])
        k = ["keputusan_berubah", "alasan1_sama", "top4_identik", "top4_jaccard"]
        baris.append({"model": nama, "W": W(np.abs(C).mean(1)), **dict(zip(k, banding(C, S >= thr, 4)))})
    d = pd.DataFrame(baris).round(4)
    d.to_csv(T / "cek_ebm.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
