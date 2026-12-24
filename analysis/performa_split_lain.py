"""Jalankan notebook skenario "none" pada split lain. Pakai: python analysis/performa_split_lain.py 43 [44 45 46]

Kode diambil langsung dari stabilitas_penjelasan_kelompok4_none.ipynb; hanya nilai SEED yang diganti, sehingga
split, tuning, threshold, dan evaluasi test diulang dari awal. Berhenti setelah evaluasi test (bagian 3 notebook).
Hasil masuk ke reports/none_seed<seed>/. Tambahkan QUICK=1 di depan perintah untuk uji kode saja.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
NOTEBOOK = AKAR / "stabilitas_penjelasan_kelompok4_none.ipynb"


def kode(seed):
    sel = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    akhir = next(i for i, c in enumerate(sel) if "test_pairwise_vs_lr.csv" in c)
    teks = "\n\n".join(sel[1 : akhir + 1])              # sel 0 hanya memasang pustaka
    assert teks.count("\nSEED = 42\n") == 1, "baris SEED di notebook berubah"
    return teks.replace("\nSEED = 42\n", f"\nSEED = {seed}\n") + "\nprint(TEST_TABLE.round(4))\nprint(PAIR_TABLE)\n"


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit(__doc__)
    for seed in map(int, sys.argv[1:]):
        akhiran = "_quick" if os.environ.get("QUICK") == "1" else ""
        env = {**os.environ, "IMBALANCE": "none", "MPLBACKEND": "Agg", "OUT_DIR": f"reports/none_seed{seed}{akhiran}"}
        print(f"=== split {seed}", flush=True)
        subprocess.run([sys.executable, "-"], input=kode(seed), text=True, cwd=AKAR, env=env, check=True)
