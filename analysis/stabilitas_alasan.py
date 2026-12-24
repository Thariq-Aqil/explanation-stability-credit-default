"""Stabilitas alasan per nasabah saat model dilatih ulang (Kelompok 4, UCI Default of Credit Card Clients).

Alur: split -> latih ulang 30x pada sampel bootstrap -> hitung atribusi lokal pada baris referensi yang
sama -> simpan. Tabel dan gambar dibuat oleh ringkas_alasan.py.

Pakai (dari folder mana saja):
    python analysis/stabilitas_alasan.py 42                  # split utama, 30 latih ulang
    B=10 python analysis/stabilitas_alasan.py 43 44 45 46    # empat split lain, 10 latih ulang
Setiap pasangan (split, model, bootstrap) disimpan ke analysis/hasil/, jadi run yang terputus bisa dilanjutkan.
Preprocessing, model, hyperparameter, dan seed bootstrap sama dengan notebook skenario "none" (seed 42).
Hyperparameter TIDAK dituning ulang pada split 43-46; threshold dihitung ulang di setiap split.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import re
import sys
import time
import warnings
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, shap, xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")

SINI = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_PATH", SINI.parent / "default of credit card clients.xls"))
OUT = Path(os.environ.get("HASIL_DIR", SINI / "hasil"))
B, N_REF = int(os.environ.get("B", 30)), 1500   # jumlah latih ulang; baris referensi untuk atribusi
PFI_SPLITS = {42}                   # split yang menghitung ulang permutation importance
CAT = ["SEX", "EDUCATION", "MARRIAGE"]
PAY = ["PAY_0"] + [f"PAY_{i}" for i in range(2, 7)]
BILL, PAMT = [f"BILL_AMT{i}" for i in range(1, 7)], [f"PAY_AMT{i}" for i in range(1, 7)]
NUM = ["LIMIT_BAL", "AGE", *PAY, *BILL, *PAMT]
VARS = ["LIMIT_BAL", *CAT, "AGE", *PAY, *BILL, *PAMT]
IDX = {v: i for i, v in enumerate(VARS)}
LOCAL = ["lr", "lr_l1", "xgb", "xgb1", "rf", "ebm"]   # punya atribusi lokal
MODELS = LOCAL + ["mlp"]                              # MLP hanya permutation importance


@lru_cache(maxsize=2)
def split(seed):
    df = pd.read_excel(DATA, header=1).rename(columns={"default payment next month": "y", "PAY_1": "PAY_0"})
    df = df.drop(columns="ID")
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    df = df.drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns="y"), df["y"].astype(int)
    Xd, _, yd, _ = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
    return train_test_split(Xd, yd, test_size=.15, stratify=yd, random_state=seed)  # Xfit, Xref, yfit, yref


def indikator(X):
    X = X.copy()
    for c in PAY:
        X[f"{c}_m2"], X[f"{c}_0"] = (X[c] == -2).astype(int), (X[c] == 0).astype(int)
    return X


def induk(kolom):
    for c in CAT:
        if kolom.startswith(c + "_"):
            return c
    m = re.fullmatch(r"(PAY_\d)_(?:m2|0)", kolom)
    return m.group(1) if m else kolom


def buat(name, seed):
    clf = {
        "lr": lambda: LogisticRegression(max_iter=3000, C=3.4702669886504163, random_state=seed),
        "lr_l1": lambda: LogisticRegression(penalty="l1", solver="liblinear", max_iter=3000, C=6.351221010640703, random_state=seed),
        "rf": lambda: RandomForestClassifier(n_estimators=300, max_depth=9, max_features=0.5779257921161397, min_samples_leaf=15, n_jobs=1, random_state=seed),
        "xgb": lambda: xgb.XGBClassifier(n_estimators=300, max_depth=5, tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed,
            colsample_bytree=0.6399165830291533, learning_rate=0.02269410575055079, min_child_weight=16, subsample=0.6163856702151521),
        "xgb1": lambda: xgb.XGBClassifier(n_estimators=1217, max_depth=1, tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed,
            colsample_bytree=0.8627622080115674, learning_rate=0.024440678788136116, min_child_weight=7, subsample=0.5579345297625649),
        "ebm": lambda: ExplainableBoostingClassifier(interactions=0, outer_bags=4, max_rounds=5000, n_jobs=1, random_state=seed,
            learning_rate=0.00571549193815661, max_bins=119, min_samples_leaf=37),
        "mlp": lambda: MLPClassifier(early_stopping=True, max_iter=300, random_state=seed, alpha=0.013826232179369865,
            hidden_layer_sizes=(64, 32), learning_rate_init=0.0005820013372709853),
    }[name]()
    skala = StandardScaler() if name in {"lr", "lr_l1", "mlp"} else "passthrough"
    ind = [f"{c}_m2" for c in PAY] + [f"{c}_0" for c in PAY]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CAT),
                             ("num", skala, NUM + ind)], verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("feats", FunctionTransformer(indikator)), ("pre", pre), ("clf", clf)])


def atribusi(name, pipe, X):
    """Atribusi lokal (baris x 23), log-odds kecuali RF (probabilitas). Kolom turunan dijumlah ke induknya."""
    Xt, clf = pipe[:-1].transform(X), pipe[-1]
    if name in {"lr", "lr_l1"}:
        M = Xt.to_numpy() * clf.coef_[0]
    elif name in {"xgb", "xgb1"}:
        M = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    elif name == "rf":
        M = shap.TreeExplainer(clf).shap_values(Xt)[:, :, 1]
    else:
        M = np.asarray(clf.eval_terms(Xt))
        assert list(clf.term_names_) == list(Xt.columns)
    out = np.zeros((len(Xt), 23), np.float32)
    for j, c in enumerate(Xt.columns):
        out[:, IDX[induk(c)]] += M[:, j]
    return out


def pfi(pipe, X, y, ulang, seed):
    """Penurunan PR-AUC saat satu prediktor diacak; semua permutasi satu ulangan diprediksi sekaligus."""
    rng, y, n = np.random.default_rng(seed), y.to_numpy(), len(X)
    dasar = average_precision_score(y, pipe.predict_proba(X)[:, 1])
    tot = np.zeros(23)
    for _ in range(ulang):
        besar = pd.concat([X] * 23, ignore_index=True)
        for j, v in enumerate(VARS):
            besar.iloc[j * n:(j + 1) * n, besar.columns.get_loc(v)] = rng.permutation(X[v].to_numpy())
        s = pipe.predict_proba(besar)[:, 1].reshape(23, n)
        tot += [dasar - average_precision_score(y, r) for r in s]
    return tot / ulang


def tugas(a):
    seed, name, b = a
    f = OUT / f"{seed}_{name}_{b}.npz"
    if f.exists():
        return
    Xf, Xr, yf, yr = split(seed)
    if b == -1:  # threshold F1 dari prediksi out-of-fold
        p = cross_val_predict(buat(name, seed), Xf, yf, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        g = np.unique(np.quantile(p, np.linspace(.40, .98, 117)))
        np.savez(f, thr=g[int(np.argmax([f1_score(yf, p >= t) for t in g]))])
        return
    i = np.random.default_rng(seed + 1000 + b).integers(0, len(Xf), len(Xf))
    pipe = buat(name, seed + b).fit(Xf.iloc[i], yf.iloc[i])
    r, d = Xr.iloc[:N_REF], {}
    d["skor"] = pipe.predict_proba(r)[:, 1]
    if name in LOCAL:
        d["A"] = atribusi(name, pipe, r)
    if seed in PFI_SPLITS:
        j = np.random.default_rng(seed); j.choice(len(Xr), 500, replace=False)
        j = j.choice(len(Xr), 1500, replace=False)   # baris PFI yang sama dengan notebook
        d["pfi_lama"] = pfi(pipe, Xr.iloc[j], yr.iloc[j], 2, seed + b)
        d["pfi_baru"] = pfi(pipe, Xr, yr, 10, seed + b)
        if b == 0:   # model TETAP, hanya acakan permutasi yang berganti: ukuran noise estimator
            d["pfi_tetap_lama"] = np.stack([pfi(pipe, Xr.iloc[j], yr.iloc[j], 2, 9000 + s) for s in range(30)])
    np.savez(f, **d)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    seeds = [int(s) for s in sys.argv[1:]] or [42]
    kerja = [(s, m, b) for s in seeds for m in (MODELS if s in PFI_SPLITS else LOCAL) for b in range(-1, B) if m in LOCAL or b >= 0]
    kerja = [k for k in kerja if not (OUT / f"{k[0]}_{k[1]}_{k[2]}.npz").exists()]
    t0 = time.time()
    with Pool(os.cpu_count()) as p:
        for n, _ in enumerate(p.imap_unordered(tugas, kerja), 1):
            if n % 10 == 0 or n == len(kerja):
                print(f"{n}/{len(kerja)} selesai, {time.time() - t0:.0f}s", flush=True)
