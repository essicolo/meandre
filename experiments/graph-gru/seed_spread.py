"""Accord des graines d'une configuration d'entraînement du modèle de graphe : perte d'entraînement moyenne de chaque époque (lue dans `train.log`), perte de validation 2019-2021 des stations vues et jamais vues (lue dans `validations.csv`), et écart entre graines de chacune.

Une configuration est un nom suivi des dossiers de ses courses, une par graine, séparés par des virgules. Les configurations se comparent à la dernière époque de chacune et, pour la plus longue, aussi à l'époque où la plus courte s'arrête.

Usage : seed_spread.py sortie.csv nom=dossier1,dossier2,... [nom=...]
"""
import re
import sys
from pathlib import Path

import polars as pl

BATCH = re.compile(r"epoch (\d+) \| batch .*?\| perte ([0-9.]+) \| debit ([0-9.]+)")


def training_curve(run):
    rows = [(int(m[1]), float(m[2]), float(m[3])) for m in BATCH.finditer((run / "train.log").read_text(encoding="utf-8"))]
    t = pl.DataFrame(rows, schema=["epoch", "perte_entrainement", "debit_entrainement"], orient="row")
    return t.group_by("epoch").agg(pl.all().mean())


rows = []
for arg in sys.argv[2:]:
    name, dirs = arg.split("=", 1)
    for d in dirs.split(","):
        run = Path(d)
        seed = int(re.search(r"-s(\d+)$", run.name)[1])
        v = pl.read_csv(run / "validations.csv")
        v = v.select("epoch", "perte_vues", pl.col("perte_jamais_vues") if "perte_jamais_vues" in v.columns else pl.lit(None, pl.Float64).alias("perte_jamais_vues"))  # un modèle entraîné sur toutes les stations n'a pas de station jamais vue
        rows.append(training_curve(run).join(v, on="epoch").with_columns(pl.lit(name).alias("configuration"), pl.lit(seed).alias("graine")))
table = pl.concat(rows).sort("configuration", "graine", "epoch")
table.write_csv(sys.argv[1])

last = table.group_by("configuration").agg(pl.col("epoch").max().alias("derniere"))
common = int(last["derniere"].min())
metrics = ["perte_entrainement", "debit_entrainement", "perte_vues", "perte_jamais_vues"]
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
for label, at in [("dernière époque de chaque configuration", table.join(last, on="configuration").filter(pl.col("epoch") == pl.col("derniere"))), (f"époque {common}, commune à toutes", table.filter(pl.col("epoch") == common))]:
    print(f"Par graine, {label}")
    print(at.select("configuration", "graine", "epoch", *metrics).sort("configuration", "graine"))
    print(f"Moyenne et écart (maximum moins minimum) entre graines, {label}")
    print(at.group_by("configuration").agg([pl.col("epoch").first()] + [e for m in metrics for e in (pl.col(m).mean().round(3).alias(f"{m}_moy"), (pl.col(m).max() - pl.col(m).min()).round(3).alias(f"{m}_ecart"))]).sort("configuration"))
# Baisse de la perte d'entraînement sur les quatre dernières époques : une configuration encore en descente n'a pas convergé.
tail = table.join(last, on="configuration").filter((pl.col("epoch") == pl.col("derniere")) | (pl.col("epoch") == pl.col("derniere") - 4))
drop = tail.sort("epoch").group_by("configuration", "graine").agg((pl.col("debit_entrainement").first() - pl.col("debit_entrainement").last()).round(3).alias("baisse_debit_4_dernieres_epoques"))
print("Baisse du terme de débit de la perte d'entraînement sur les quatre dernières époques")
print(drop.sort("configuration", "graine"))
