"""Cibles auxiliaires de plusieurs modèles sur une même période : temps de vidange des jours secs d'été et part ruisselée des orages d'été, rapport simulé sur observé.

Mêmes définitions que `admissibility.py` (pluie de bassin du forçage, jours secs, épisodes d'orage par classe de pluie et par humidité préalable), appliquées à des séries de débit aux stations venues de modèles différents. Chaque série est un `.npz` (`q_sim`, `dates`, `station_ids`) ou un `.csv` (colonne de dates puis une colonne par station) ; seuls les jours de la période comptent.

    python experiments/graph-gru/aux_compare.py config.toml --data-root R --start 2019-01-01 --end 2024-12-31 --series graphe=stations.csv physique=v1.npz
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402


def read_series(path, ids, dates):
    path = Path(path)
    if path.suffix == ".csv":
        t = pd.read_csv(path, index_col=0, parse_dates=True)
        assert list(t.columns) == ids
        return t.reindex(dates).to_numpy(np.float64)
    z = np.load(path, allow_pickle=True)
    assert [str(s) for s in z["station_ids"]] == ids
    j = pd.DatetimeIndex(z["dates"]).get_indexer(dates)
    out = np.full((dates.size, len(ids)), np.nan)
    out[j >= 0] = z["q_sim"][j[j >= 0]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--aux-root", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--series", nargs="+", required=True)  # nom=chemin
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg["data"]["root"] = args.data_root
    r_ = Path(args.aux_root)
    cfg["data"].update(auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    D = tg.load(cfg, "all", whole=True)
    dates = pd.DatetimeIndex(D["dates"])
    i0, i1 = int(dates.searchsorted(pd.Timestamp(args.start))), int(dates.searchsorted(pd.Timestamp(args.end), side="right"))
    period = slice(i0, i1)
    st = D["st"]
    q_obs = st["q_obs"][:i1].astype(np.float64)
    to_m3s = D["g"]["area_km2_physical"][st["station_idx"]] / 86.4
    p_basin = tg.basin_precip(D)[:i1]
    months = dates[:i1].month.to_numpy()
    band = cfg["loss"]["band"]
    low, high, tau = tg.recession_masks((q_obs / to_m3s)[period], p_basin[period], months[period], cfg["recession"])
    storms = tg.storm_targets({"dates": D["dates"][:i1], "apport": p_basin, "q_obs": q_obs}, np.arange(i0, i1), to_m3s, D["ids"])
    rows = []
    for item in args.series:
        name, path = item.split("=", 1)
        q_sim = read_series(path, D["ids"], dates[:i1])
        ok = np.isfinite(q_sim[period]).all(0)
        sim_mm = torch.tensor(np.nan_to_num(q_sim / to_m3s))
        fit = torch.tensor(ok)
        _, ratios, _ = tg.recession_term(sim_mm[period], torch.tensor(low), torch.tensor(high), torch.tensor(tau), fit)
        s = tg.storm_term(sim_mm[period], storms, fit)
        row = dict(modele=name, stations=int(ok.sum()), vidange_bas=ratios[0], vidange_haut=ratios[1], **{k: v for k, v in s.items() if k.startswith("orages_rapport")})
        values = [v for k, v in row.items() if k not in ("modele", "stations") and np.isfinite(v)]
        row["admissible"] = bool(all(1.0 / band <= v <= band for v in values))
        rows.append(row)
    tab = pl.DataFrame(rows)
    print(f"Cibles auxiliaires, {args.start} à {args.end}, plage admise {1 / band:.2f} à {band:.2f} (rapport simulé sur observé, médiane des stations pour la vidange, moyenne géométrique des épisodes pour les orages)")
    with pl.Config(tbl_cols=-1, tbl_width_chars=300, float_precision=2):
        print(tab)
    if args.out:
        tab.write_csv(args.out)


if __name__ == "__main__":
    main()
