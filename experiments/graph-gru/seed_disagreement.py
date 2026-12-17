"""Où les graines d'une même configuration du modèle de graphe divergent : par station, par terme de la perte, par mois et par classe de débit.

Chaque groupe de la recette réunit les courses d'une configuration, une par graine, lues à la même époque. Pour chaque période (entraînement 2003-2018, validation 2019-2021), la perte des sept termes est calculée par station et par graine (`validation_table` du banc de colonne, seuils de pointe au quantile des débits observés d'entraînement) ; l'écart entre graines (maximum moins minimum) se lit par station, puis se résume : part portée par le dixième des stations où il est le plus grand, écart des stations vues et jamais vues, terme qui le porte. Sur le débit lui-même, la variance entre graines du débit simulé, divisé par le débit moyen observé de la station sur 2003-2018, se répartit par mois et par classe de débit observé (bas débits sous le quantile 0,3 de la station, hauts débits au-dessus du quantile 0,9).

Usage : seed_disagreement.py recette.toml dossier_de_sortie
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "learned-column"))
from fit_basins import validation_table  # noqa: E402

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
dc = rc["disagreement"]
cfg = tomllib.loads(Path(dc["base_config"]).read_text(encoding="utf-8"))
p, w = cfg["period"], cfg["loss"]
root = Path(dc["data_root"])
torch.set_num_threads(1)

st = np.load(root / "stations.npz", allow_pickle=True)
dates = pd.DatetimeIndex(np.load(root / "dates.npy"))
ids = [str(s) for s in st["station_ids"]]
q_obs_all = st["q_obs"].astype(np.float64)
recon_all = st["reconstructed"].astype(bool)
folds = pd.read_csv(dc["folds_csv"], index_col=0)["pli"].reindex(ids).to_numpy()
periods = {"entrainement": (p["score_start"], p["train_end"]), "validation": (p["val_start"], p["val_end"])}
i_tr = (dates >= p["score_start"]) & (dates <= p["train_end"])
scale = np.nanmean(q_obs_all[i_tr], axis=0)
low = np.nanquantile(q_obs_all[i_tr], dc["low_quantile"], axis=0)
high = np.nanquantile(q_obs_all[i_tr], dc["high_quantile"], axis=0)
thresholds = []
for s in range(len(ids)):
    qq = q_obs_all[(dates >= p["train_start"]) & (dates <= p["train_end"]), s]
    qq = qq[np.isfinite(qq)]
    thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
thresholds = torch.tensor(thresholds, dtype=torch.float64)


def load_series(run, epoch):
    z = np.load(Path(run) / f"series-e{epoch:02d}.npz", allow_pickle=True)
    assert [str(s) for s in z["station_ids"]] == ids, f"{run} : stations dans un autre ordre"
    j = pd.DatetimeIndex(z["dates"]).get_indexer(dates)
    q = np.full(q_obs_all.shape, np.nan)
    ok = j >= 0
    q[ok] = z["q_sim"][j[ok]]
    return q


pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
for g in dc["groups"]:
    sims = np.stack([load_series(r, g["epoch"]) for r in g["runs"]])
    held = folds == g["held_fold"]
    print(f"\n=== {g['name']} : {len(g['runs'])} graines, époque {g['epoch']}, {int(held.sum())} stations jamais vues")
    rows = []
    for pname, (a, b) in periods.items():
        m = (dates >= a) & (dates <= b)
        doy = torch.tensor(dates[m].dayofyear.to_numpy())
        for k, sim in enumerate(sims):
            t = validation_table(torch.tensor(q_obs_all[m]), torch.tensor(np.nan_to_num(sim[m], nan=0.0)), doy, thresholds, ids)
            t["perte"] = t.sum(axis=1)
            t["station"], t["graine"], t["periode"] = ids, k, pname
            rows.append(pl.from_pandas(t.reset_index(drop=True)))
    table = pl.concat(rows).with_columns(pl.Series("jamais_vue", np.tile(held, len(rows))))
    table = table.filter(pl.col("perte").is_finite())
    table.write_csv(out_dir / f"perte-stations-{g['name']}.csv")
    terms = [c for c in table.columns if c not in ("station", "graine", "periode", "jamais_vue")]
    spread = table.group_by("periode", "station", "jamais_vue").agg([(pl.col(c).max() - pl.col(c).min()).alias(c) for c in terms] + [pl.col("perte").mean().alias("perte_moyenne")])
    spread.write_csv(out_dir / f"ecart-stations-{g['name']}.csv")
    # Concentration : part de la somme des écarts de perte portée par le dixième des stations où l'écart est le plus grand.
    conc = spread.sort("perte", descending=True).group_by("periode", "jamais_vue", maintain_order=True).agg(pl.len().alias("stations"), pl.col("perte").median().round(3).alias("ecart_median"), pl.col("perte").mean().round(3).alias("ecart_moyen"), (pl.col("perte").head(pl.len() // 10 + 1).sum() / pl.col("perte").sum()).round(2).alias("part_du_dixieme_le_plus_ecarte"), pl.col("perte_moyenne").median().round(3).alias("perte_mediane"))
    print("Écart de perte entre graines par station (maximum moins minimum) ; concentration sur le dixième des stations les plus écartées")
    print(conc.sort("periode", "jamais_vue"))
    print("Écart médian entre graines, par terme de la perte")
    print(spread.group_by("periode", "jamais_vue").agg([pl.col(c).median().round(3) for c in terms]).sort("periode", "jamais_vue"))
    print("Stations les plus écartées en validation (écart de perte, perte moyenne, terme dominant de l'écart)")
    top = spread.filter(pl.col("periode") == "validation").sort("perte", descending=True).head(12)
    term_cols = [c for c in terms if c != "perte"]
    print(top.with_columns(pl.concat_list(term_cols).list.arg_max().map_elements(lambda i: term_cols[i], return_dtype=pl.Utf8).alias("terme_dominant")).select("station", "jamais_vue", pl.col("perte").round(3).alias("ecart"), pl.col("perte_moyenne").round(3), "terme_dominant"))
    # Variance entre graines du débit simulé divisé par le débit moyen observé, par mois et par classe de débit observé, jours observés non reconstitués.
    var = np.nanvar(sims / scale, axis=0)
    obs = q_obs_all
    valid = np.isfinite(obs) & ~recon_all & np.isfinite(var)
    regime = np.where(obs < low, "bas", np.where(obs > high, "haut", "moyen"))
    month = np.broadcast_to(dates.month.to_numpy()[:, None], obs.shape)
    for pname, (a, b) in periods.items():
        m = np.broadcast_to(((dates >= a) & (dates <= b))[:, None], obs.shape) & valid
        for label, mask in [("vues", m & ~held[None, :]), ("jamais vues", m & held[None, :])]:
            if not mask.any():
                continue
            d = pl.DataFrame({"mois": month[mask], "regime": regime[mask], "variance": var[mask]})
            total = d["variance"].sum()
            print(f"Variance entre graines du débit relatif, {pname}, stations {label} : part par classe de débit (part des jours entre parenthèses)")
            print(d.group_by("regime").agg((pl.col("variance").sum() / total).round(3).alias("part_variance"), (pl.len() / d.height).round(3).alias("part_jours"), pl.col("variance").mean().sqrt().round(4).alias("ecart_type_moyen")).sort("regime"))
            print(f"... par mois")
            print(d.group_by("mois").agg((pl.col("variance").sum() / total).round(3).alias("part_variance"), (pl.len() / d.height).round(3).alias("part_jours")).sort("mois").transpose(include_header=True))
