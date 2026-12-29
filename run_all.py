"""Run every script in analysis/ in the right order (Windows, macOS, and Linux).

    python run_all.py          run all steps
    python run_all.py --list   show the steps without running them

Finished retrainings are saved in analysis/hasil/ and analysis/hasil_tanpa/, so an interrupted run can be started
again with the same command. The notebooks are not part of this script; see the README, step 3.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [  # script, arguments, retrainings per split (None: not used), what it gives
    ("stabilitas_alasan.py", ["42"], 30, "retraining on the primary split"),
    ("stabilitas_alasan.py", ["43", "44", "45", "46"], 10, "retraining on the four other splits"),
    ("ringkas_alasan.py", [], None, "Table V, Table VI, Fig. 1"),
    ("bandingkan_tingkat.py", [], None, "Table VIII"),
    ("contoh_nasabah.py", [], None, "Table VII"),
    ("analisis_tambahan.py", [], None, "supporting numbers in Section IV"),
    ("cek_ebm.py", [], None, "EBM with 14 outer bags"),
    ("cek_atribusi.py", [], None, "additive attributions versus SHAP"),
    ("tanpa_sex_marriage.py", ["42"], 30, "retraining without SEX and MARRIAGE, primary split"),
    ("tanpa_sex_marriage.py", ["43", "44", "45", "46"], 10, "the same for the four other splits"),
    ("tanpa_sex_marriage.py", ["ringkas"], None, "results without SEX and MARRIAGE, Section IV-E"),
]

if __name__ == "__main__":
    for i, (script, args, b, gives) in enumerate(STEPS, 1):
        print(f"[{i}/{len(STEPS)}] analysis/{script} {' '.join(args)}  ->  {gives}", flush=True)
        if "--list" in sys.argv:
            continue
        env = {**os.environ, **({"B": str(b)} if b else {})}
        start = time.time()
        subprocess.run([sys.executable, str(ROOT / "analysis" / script), *args], env=env, check=True)
        print(f"      done in {time.time() - start:.0f} s", flush=True)
