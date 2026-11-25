"""Grille de sensibilité du modèle du 21 novembre : chaque sortie du champ spatial multipliée par 0,8 puis par 1,2 après ses contraintes, plus la référence ; un fichier de variantes par tâche Narval et la liste des tâches.

Usage : python experiments/sensitivity-1125/make_grid.py <champs.npz> <nombre de tâches>
Le fichier des champs est celui de MEANDRE_DUMP_CHAMPS (une clé par sortie du champ, plus node_ids).
"""
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).parent
outputs = [k for k in np.load(sys.argv[1]).files if k != "node_ids"]
n_tasks = int(sys.argv[2])
variants = [("base", None, None)] + [(f"{o}-x{f}", o, f) for o in outputs for f in (0.8, 1.2)]
chunks = [variants[i::n_tasks] for i in range(n_tasks)]
settings = "MEANDRE_SOL_SORTIES_IMPLICITES=1 MEANDRE_FONTE_DIURNE=1 MEANDRE_CHAMPS_IMPOSES={DERIVES}/auxiliaires/carte-fonte-diurne-mi.parquet MEANDRE_ROUTAGE_SCHEMA=travel_time MEANDRE_ROUTAGE_CELERITE=0.7 MEANDRE_DEMANDE_EAU_LIBRE=reference MEANDRE_NAPPE_EXTRACTION_PLAFONNEE=1 MEANDRE_MH_EVAP_PLAFONNEE=1 MEANDRE_GEL_SCHEMA=relaxed MEANDRE_K_ENTRE_COUCHES=harmonic MEANDRE_NAPPE_BOUSSINESQ=1 MEANDRE_NAPPE_LONGUEUR_VERSANT={DERIVES}/auxiliaires/longueur-versant-grhq.parquet MEANDRE_CANOPY_INTERCEPTION=1 MEANDRE_KC_BORNES_COUVERT=1 ETL_HELDOUT=2022-01-01,2024-12-31"
lines = ["# Grille de sensibilité du 2026-11-25 (experiments/sensitivity-1125/make_grid.py) : modèle du 21 novembre, carte de fonte à mi-chemin, cycle diurne, sorties implicites du sol ; une tâche par fichier de variantes."]
for i, chunk in enumerate(chunks):
    path = here / f"variantes-{i}.toml"
    text = [f"# Tâche {i} : {len(chunk)} variantes."]
    for name, output, factor in chunk:
        text += ["", "[[variant]]", f'name = "{name}"']
        if output:
            text += [f"multipliers = {{ {output} = {factor} }}"]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    lines.append(f"experiments/unified-profile/recipe-unified.toml {{PROJET}}/meandre/points-de-reprise/best-quebec-etl-zero-unifie-1120.pt experiments/sensitivity-1125/{path.name} {{TRAVAIL}}/meandre/sensibilite-1125 {settings}")
(here / "taches.list").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(variants)} variantes, {n_tasks} tâches, {len(outputs)} sorties")
