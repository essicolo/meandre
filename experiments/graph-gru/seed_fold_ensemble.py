"""Ensemble de graines et de plis du modèle de graphe, entièrement déclaré par une recette : aucune graine ni aucun pli ne se choisit à la main.

La recette (`[ensemble]`) nomme la configuration du modèle, la liste des graines et le nombre d'époques ; `[folds]` donne le nombre de plis. Les plis se construisent ici, une fois, de façon déterministe : les stations dont les bassins amont se touchent forment un groupe indivisible (une station écartée n'a donc jamais de station entraînée en amont ni en aval) ; les groupes, du plus grand au plus petit (égalité départagée par le premier identifiant), vont au pli qui compte le moins de stations (égalité départagée par le rang du pli). Chaque station est écartée une fois et une seule. Les plis s'écrivent dans `bench_folds` des données sous le nom `c9_<prefix>-<k>.csv`, colonne `ecartee`, que `train_graph.py --fold <prefix>-<k>` lit.

Pour chaque graine, l'entraînement sur toutes les stations (`all`) puis un entraînement par pli, chacun dans `<sortie>/<pli>-s<graine>`, avec la configuration de base dont seule la graine change. Une épreuve de réglage déclare en plus `[ensemble] runs` (sous-ensemble de `all` et des noms de plis) et `[ensemble.overrides.<section>]` (clé = valeur, remplacée sur la ligne unique `clé = ...` de cette section de la configuration, ou ajoutée en fin de section si la configuration de base, antérieure au réglage, ne la porte pas). Un entraînement dont la série de la dernière époque existe est sauté, ce qui permet de reprendre. Avant chaque entraînement, attente d'une carte sans autre calcul.

Usage : seed_fold_ensemble.py recette.toml sortie
"""
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from train_graph import independent_groups, upstream_sets

HERE = Path(__file__).resolve().parent
rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ec, fc = rc["ensemble"], rc["folds"]
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
data_root = Path(ec["data_root"])
log_path = out / "chaine.log"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# Plis par groupes de bassins indivisibles.
g = np.load(data_root / "graph.npz")
st = np.load(data_root / "stations.npz", allow_pickle=True)
ids = [str(s) for s in st["station_ids"]]
groups = [sorted(ids[i] for i in members) for members, _ in independent_groups(upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0]))]
groups.sort(key=lambda m: (-len(m), m[0]))
fold_of, counts = {}, [0] * fc["count"]
for members in groups:
    k = int(np.argmin(counts))
    counts[k] += len(members)
    for s in members:
        fold_of[s] = k
fold_names = [f"{fc['prefix']}-{k}" for k in range(fc["count"])]
fold_dir = data_root / "bench-folds"
for k, name in enumerate(fold_names):
    table = pd.DataFrame({"ecartee": [fold_of[s] == k for s in ids]}, index=ids)
    target = fold_dir / f"c9_{name}.csv"
    if target.exists():
        assert pd.read_csv(target, index_col=0)["ecartee"].equals(table["ecartee"]), f"{target} existe et diffère des plis recalculés"
    else:
        table.to_csv(target)
pd.DataFrame({"station": ids, "pli": [fold_of[s] for s in ids]}).to_csv(out / "plis.csv", index=False)
log(f"{len(ids)} stations, {len(groups)} groupes de bassins (plus grand : {len(groups[0])} stations), plis de {', '.join(str(c) for c in counts)} stations")

# Entraînements.
base = Path(ec["base_config"]).read_text(encoding="utf-8")
assert len(re.findall(r"(?m)^seed = \d+$", base)) == 1, "la configuration de base doit porter une seule ligne seed = n"
for section, table in ec.get("overrides", {}).items():
    head = re.search(rf"(?m)^\[{re.escape(section)}\]$", base)
    assert head, f"section [{section}] absente de la configuration de base"
    nxt = re.search(r"(?m)^\[", base[head.end():])
    end = head.end() + nxt.start() if nxt else len(base)
    block = base[head.end():end]
    for key, value in table.items():
        pattern = rf"(?m)^{re.escape(key)} = [^#\n]*"
        found = len(re.findall(pattern, block))
        assert found <= 1, f"[{section}] porte plusieurs lignes {key} = ..."
        line = f"{key} = {value!r}".replace("'", '"').replace("True", "true").replace("False", "false")
        if found:
            block = re.sub(pattern, lambda m: line + " ", block)
            log(f"réglage modifié : [{section}] {key} = {value}")
        else:  # clé absente de la configuration de base, antérieure au réglage : ajoutée en fin de section
            block = block.rstrip("\n") + "\n" + line + "\n\n"
            log(f"réglage ajouté : [{section}] {key} = {value}")
    base = base[:head.end()] + block + base[end:]
runs = ec.get("runs", ["all"] + fold_names)
assert set(runs) <= set(["all"] + fold_names), f"runs inconnus : {set(runs) - set(['all'] + fold_names)}"


def gpu_busy():
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return bool(apps)


for seed in ec["seeds"]:
    for fold in runs:
        run = out / f"{fold}-s{seed}"
        if (run / f"series-e{ec['epochs']:02d}.npz").exists():
            continue
        run.mkdir(parents=True, exist_ok=True)
        config = out / f"{fold}-s{seed}.toml"
        config.write_text(re.sub(r"(?m)^seed = \d+$", f"seed = {seed}", base), encoding="utf-8")
        while gpu_busy():
            log("carte occupée, attente")
            time.sleep(ec["gpu_wait_seconds"])
        log(f"graine {seed}, pli {fold} lancé")
        with (run / "train.log").open("w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, str(HERE / "train_graph.py"), str(config), str(run), "--fold", fold, "--epochs", str(ec["epochs"]), "--no-initial-validation", "--data-root", str(data_root)], stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"graine {seed}, pli {fold} terminé, code {code}")
log("fini")
(out / "fini.txt").write_text("fini\n", encoding="utf-8")
