"""Passe provinciale de chaque entraînement de `seed_fold_ensemble.py`, prélèvements inclus : débit de tous les tronçons de 2001 à la fin du forçage, et débits aux stations en `province/stations-2001-2024.npz` (avec les débits observés), lisibles par `seed_fold_assemble.py`.

Les passes partent après la fin des entraînements (`fini.txt`), l'une après l'autre, chacune après attente d'une carte sans autre calcul. Une passe dont le fichier des stations existe est sautée.

Usage : seed_fold_province.py recette.toml sortie-ensemble
"""
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ec, fc, pc = rc["ensemble"], rc["folds"], rc["province"]
root = Path(sys.argv[2])
log_path = root / "province.log"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_busy():
    return bool(subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())


while not (root / "fini.txt").exists():
    time.sleep(ec["gpu_wait_seconds"])
data_root = Path(pc["data_root"])
st = np.load(data_root / "stations.npz", allow_pickle=True)
all_dates = pd.DatetimeIndex(np.load(data_root / "dates.npy"))
ids = [str(s) for s in st["station_ids"]]
for seed in ec["seeds"]:
    for fold in ["all"] + [f"{fc['prefix']}-{k}" for k in range(fc["count"])]:
        run = root / f"{fold}-s{seed}"
        target = run / "province" / "stations-2001-2024.npz"
        model = run / f"modele-e{ec['epochs']:02d}.pt"
        if target.exists() or not model.exists():
            continue
        while gpu_busy():
            log("carte occupée, attente")
            time.sleep(ec["gpu_wait_seconds"])
        log(f"passe provinciale, graine {seed}, pli {fold}")
        with (run / "province.log").open("w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, str(HERE / "predict_province.py"), str(run / "config.toml"), str(model), str(run / "province"), "--data-root", str(data_root), "--aux-root", pc["aux_root"]], stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            log(f"échec, code {code}")
            continue
        t = pd.read_csv(run / "province" / "stations.csv", index_col=0, parse_dates=True)
        assert list(t.columns) == ids
        np.savez_compressed(target, dates=t.index.values, station_ids=np.array(ids), q_sim=t.to_numpy(np.float32), q_obs=st["q_obs"][all_dates.get_indexer(t.index)].astype(np.float32))
        log(f"écrit {target}")
log("fini")
(root / "province-fini.txt").write_text("fini\n", encoding="utf-8")
