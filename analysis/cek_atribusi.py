"""Atribusi bawaan model aditif sama dengan SHAP? Pakai: python analysis/cek_atribusi.py

XGB-1: kontribusi pohon dibandingkan dengan shap.TreeExplainer.
LR: koefisien x fitur dibandingkan dengan SHAP linear (rata-rata data latih sebagai acuan).
Menulis tabel/cek_atribusi.csv; kolom "dipusatkan" memakai atribusi yang dikurangi rata-ratanya, seperti di paper.
"""
import numpy as np
import pandas as pd
import shap

import stabilitas_alasan as s
from ringkas_alasan import T


def ke_23(M, kolom):
    out = np.zeros((len(M), 23))
    for j, c in enumerate(kolom):
        out[:, s.IDX[s.induk(c)]] += M[:, j]
    return out


def main():
    Xf, Xr, yf, _ = s.split(42)
    i = np.random.default_rng(1042).integers(0, len(Xf), len(Xf))
    kat = [s.IDX[v] for v in s.CAT]
    num = [j for j in range(23) if j not in kat]
    baris = []
    for m in ("xgb1", "lr"):
        p = s.buat(m, 42).fit(Xf.iloc[i], yf.iloc[i])
        r = Xr.iloc[: s.N_REF]
        Xt, asli = p[:-1].transform(r), s.atribusi(m, p, r).astype(float)
        if m == "xgb1":
            S = shap.TreeExplainer(p[-1]).shap_values(Xt)
        else:
            S = (Xt.to_numpy() - p[:-1].transform(Xf.iloc[i]).to_numpy().mean(0)) * p[-1].coef_[0]
        S = ke_23(S, Xt.columns)
        d, dc = np.abs(asli - S), np.abs((asli - asli.mean(0)) - (S - S.mean(0)))
        baris.append({"model": m, "selisih_maks_20_numerik": d[:, num].max(), "selisih_maks_3_kategori": d[:, kat].max(),
                      "selisih_maks_dipusatkan": dc.max()})
    t = pd.DataFrame(baris)
    t.to_csv(T / "cek_atribusi.csv", index=False, float_format="%.2e")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
