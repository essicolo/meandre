"""Admissibilité d'un modèle de graphe sur les cibles auxiliaires, à partir des séries enregistrées à la validation (`series-eNN.npz`).

Pour les stations écartées du pli et pour les stations d'entraînement, sur la période du début du score à la fin de la validation : rapport simulé sur observé des temps de vidange des jours secs d'été (bas et hauts débits) et de la part ruisselée des orages d'été (par classe de pluie, par humidité préalable). Une station écartée n'a servi à aucune perte, donc toute la période est indépendante pour elle. La plage admise est [1 / band, band] de la section [loss].

    python experiments/graph-gru/admissibility.py experiments/graph-gru/config.toml D:/meandre-data/graph-gru/runs/pli0 --fold 0 --epoch 4
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("run")
    ap.add_argument("--fold", default="all")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--data-root", default="")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        r_ = Path(args.data_root)
        cfg["data"].update(root=str(r_), auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    D = tg.load(cfg, args.fold)
    z = np.load(Path(args.run) / f"series-e{args.epoch:02d}.npz")
    assert list(z["station_ids"]) == list(D["ids"]), "séries et stations du jeu diffèrent"
    end = z["q_sim"].shape[0]
    dates = D["days"][:end]
    p = cfg["period"]
    i0 = int(np.searchsorted(D["dates"], np.datetime64(p["score_start"])))
    period = slice(i0, end)
    st = D["st"]
    to_m3s = D["g"]["area_km2_physical"][st["station_idx"]] / 86.4
    q_obs = z["q_obs"].astype(np.float64)
    q_sim = z["q_sim"].astype(np.float64)
    p_basin = tg.basin_precip(D)[:end]
    months = dates.month.to_numpy()
    band = cfg["loss"]["band"]
    low, high, tau = tg.recession_masks((q_obs / to_m3s)[period], p_basin[period], months[period], cfg["recession"])
    storms = tg.storm_targets({"dates": D["dates"][:end], "apport": p_basin, "q_obs": q_obs}, np.arange(i0, end), to_m3s, D["ids"])
    sim_mm = torch.tensor(q_sim / to_m3s)
    rows = []
    for name, mask in (("ecartees", D["held"]), ("entrainement", ~D["held"])):
        fit = torch.tensor(mask)
        _, ratios, _ = tg.recession_term(sim_mm[period], torch.tensor(low), torch.tensor(high), torch.tensor(tau), fit)
        s = tg.storm_term(sim_mm[period], storms, fit)  # les jours des épisodes sont comptés depuis le début de la période
        row = dict(stations=name, n=int(mask.sum()), vidange_bas=ratios[0], vidange_haut=ratios[1], **{k: v for k, v in s.items() if k.startswith("orages_rapport")})
        values = [v for k, v in row.items() if k not in ("stations", "n") and np.isfinite(v)]
        row["admissible"] = bool(all(1.0 / band <= v <= band for v in values))
        rows.append(row)
    tab = pl.DataFrame(rows)
    print(f"Admissibilité, époque {args.epoch}, pli {args.fold}, {str(D['dates'][i0])[:10]} à {str(D['dates'][end - 1])[:10]}, plage admise {1 / band:.2f} à {band:.2f} (rapport simulé sur observé, médiane des stations pour la vidange, moyenne géométrique des épisodes pour les orages)")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=2):
        print(tab)
    tab.write_csv(Path(args.run) / f"admissibilite-e{args.epoch:02d}.csv")


if __name__ == "__main__":
    main()
