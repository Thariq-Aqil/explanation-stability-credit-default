"""Ringkas analysis/hasil/ menjadi tabel CSV dan Gambar 1. Pakai: python analysis/ringkas_alasan.py"""
import os
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SINI = Path(__file__).resolve().parent
H, T = Path(os.environ.get("HASIL_DIR", SINI / "hasil")), Path(os.environ.get("TABEL_DIR", SINI / "tabel"))
VARS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", *[f"PAY_{i}" for i in range(2, 7)],
        *[f"BILL_AMT{i}" for i in range(1, 7)], *[f"PAY_AMT{i}" for i in range(1, 7)]]
GRUP = {"PAY": range(5, 11), "BILL": range(11, 17), "PAY_AMT": range(17, 23), "DEMO": range(1, 5), "LIMIT": [0]}
G = [list(g) for g in GRUP.values()]
KE_GRUP = np.array([next(i for i, g in enumerate(G) if j in g) for j in range(23)])
NAMA = {"rf": "Random forest", "ebm": "EBM", "xgb": "XGBoost", "lr": "Logistic reg.", "xgb1": "XGB-1", "lr_l1": "Logistic reg. (L1)", "mlp": "MLP"}


def W(V):
    m, n = V.shape; R = np.apply_along_axis(rankdata, 1, V)
    t = sum(((c := np.unique(r, return_counts=True)[1]) ** 3 - c).sum() for r in R)
    return 12 * ((R.sum(0) - m * (n + 1) / 2) ** 2).sum() / (m**2 * (n**3 - n) - m * t)


def muat(s, m):
    F = [H / f"{s}_{m}_{b}.npz" for b in range(30)]; F = [np.load(f) for f in F if f.exists()]
    return F, (float(np.load(H / f"{s}_{m}_-1.npz")["thr"]) if (H / f"{s}_{m}_-1.npz").exists() else None)


def alasan(C, k):
    """Topeng k atribusi terbesar yang MENAIKKAN risiko, dan alasan nomor satu. C: (model, baris, fitur)."""
    top = np.argsort(-C, axis=2)[:, :, :k]; M = np.zeros(C.shape, bool)
    np.put_along_axis(M, top, True, 2); return M & (C > 0), top[:, :, 0]


def banding(C, D, k):
    """Rata-rata antar pasangan model, hanya nasabah yang dinilai berisiko oleh KEDUA model."""
    M, t1 = alasan(C, k); r = []
    for i, j in combinations(range(len(C)), 2):
        d = D[i] & D[j]; I = (M[i] & M[j]).sum(1)[d]; U = (M[i] | M[j]).sum(1)[d]
        r.append(((D[i] != D[j]).mean(), (t1[i] == t1[j])[d].mean(), (I == U).mean(), (I / np.maximum(U, 1)).mean()))
    return np.mean(r, 0)


def main():
    T.mkdir(exist_ok=True)
    baris, ens, acak, pf = [], [], [], []
    rng = np.random.default_rng(0)
    PARTISI = [np.split(rng.permutation(23), [6, 12, 18, 22]) for _ in range(500)]
    for s in range(42, 47):
        for m in ["rf", "ebm", "xgb", "lr", "xgb1", "lr_l1"]:
            F, thr = muat(s, m)
            if len(F) < 5 or thr is None: continue
            A = np.stack([f["A"] for f in F]).astype(float); S = np.stack([f["skor"] for f in F])
            C = A - A.mean(1, keepdims=True); D = S >= thr; V = np.abs(C).mean(1)
            b = {"split": s, "model": m, "B": len(F), "W": W(V), "n_berisiko": D.sum(1).mean()}
            b["keputusan_berubah"], b["alasan1_sama"], b["top4_identik"], b["top4_jaccard"] = banding(C, D, 4)
            for k in (1, 2, 3): b[f"top{k}_identik"] = banding(C, D, k)[2]
            # bagian alasan yang berganti tetapi masih dalam kelompok yang sama (mis. BILL_AMT1 -> BILL_AMT2)
            M, _ = alasan(C, 4); Mg = np.stack([M[:, :, g].any(2) for g in G], 2)
            b["top4_kelompok_identik"] = np.mean([(Mg[i] == Mg[j]).all(1)[D[i] & D[j]].mean() for i, j in combinations(range(len(C)), 2)])
            CG = np.stack([C[:, :, g].sum(2) for g in G], 2)
            b["kelompok_top2_identik"] = banding(CG, D, 2)[2]
            baris.append(b)
            if s == 42:
                rg = [W(np.stack([V[:, p].sum(1) for p in q], 1)) for q in PARTISI]
                wg = W(np.stack([V[:, g].sum(1) for g in G], 1))
                acak.append({"model": m, "W_23": b["W"], "W_5_asli": wg, "W_5_acak_median": np.median(rg), "acak_p5": np.quantile(rg, .05), "acak_p95": np.quantile(rg, .95), "proporsi_acak>=asli": np.mean(np.array(rg) >= wg)})
                lg = (lambda p: p) if m == "rf" else (lambda p: np.log(p / (1 - p)))   # skala yang dijelaskan atribusi
                Z, tz = lg(S), lg(thr)
                for K in (1, 3, 5, 10, 15):   # rata-rata K model; kelompok model yang dibandingkan tidak beririsan
                    if len(F) < 2 * K: continue
                    h = []
                    for _ in range(50 if K > 1 else 1):
                        p = rng.permutation(len(F))[: len(F) // K * K].reshape(-1, K)
                        h.append(banding(C[p].mean(1), Z[p].mean(1) >= tz, 4))
                    ens.append({"model": m, "K": K, **dict(zip(["keputusan_berubah", "alasan1_sama", "top4_identik", "top4_jaccard"], np.mean(h, 0)))})
    for m in NAMA:
        F, _ = muat(42, m)
        if len(F) < 5 or "pfi_baru" not in F[0]: continue
        tetap = [f["pfi_tetap_lama"] for f in F if "pfi_tetap_lama" in f]
        pf.append({"model": m, "B": len(F), "W_lama_2x1500": W(np.stack([f["pfi_lama"] for f in F])), "W_baru_10x3596": W(np.stack([f["pfi_baru"] for f in F])), "W_model_tetap_2x1500": W(tetap[0]) if tetap else np.nan})
    baris, ens, acak, pf = map(pd.DataFrame, (baris, ens, acak, pf))
    for n, d in [("alasan_per_split", baris), ("rata_rata_model", ens), ("kelompok_acak", acak), ("pfi", pf)]:
        d.round(4).to_csv(T / f"{n}.csv", index=False); print(f"\n== {n}\n{d.round(3).to_string(index=False)}")

    # ---------- gambar (split 42) ----------
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for m, c, mk in [("rf", "#1f3a5f", "o"), ("ebm", "#c0392b", "D"), ("xgb", "#2e8b57", "s"), ("lr", "#b8860b", "^")]:
        e = ens[ens.model == m]; ax.plot(e.K, e.top4_identik, color=c, marker=mk, ms=4, lw=1.3, label=NAMA[m])
    ax.set_xticks([1, 3, 5, 10, 15]); ax.set_ylim(0, 1); ax.set_xlabel("Number of retrained models averaged (K)"); ax.set_ylabel("Same four reasons")
    ax.grid(axis="y", color="#eceff2", lw=.6); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(T / "gambar1_rata_rata_model.png", dpi=300); fig.savefig(T / "gambar1_rata_rata_model.pdf")


if __name__ == "__main__":
    main()
