"""Part ruisselée des orages d'été, observée et simulée, station par station, à partir des séries enregistrées à la validation.

Même définition des épisodes que le terme de perte (`fit_hillslope.storm_targets`), de 2003 à la fin de la validation. Pour chaque station d'au moins huit épisodes : moyenne géométrique des parts observée et simulée, et leur rapport ; résumé par groupe (stations écartées du pli, stations d'entraînement) et par territoire.

    python experiments/graph-gru/storm_by_station.py config.toml runs/pli-2-cellule --fold 2 --epoch 10 --data-root ...
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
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
    i0 = int(np.searchsorted(D["dates"], np.datetime64(cfg["period"]["score_start"])))
    st = D["st"]
    to_m3s = D["g"]["area_km2_physical"][st["station_idx"]] / 86.4
    p_basin = tg.basin_precip(D)[:end]
    storms = tg.storm_targets({"dates": D["dates"][:end], "apport": p_basin, "q_obs": z["q_obs"].astype(np.float64)}, np.arange(i0, end), to_m3s, D["ids"])
    q = torch.tensor(z["q_sim"][i0:end].astype(np.float64) / to_m3s)  # les jours des épisodes sont comptés depuis le début de la période
    lag = torch.arange(8)
    window = q[(storms["t"][:, None] - 1 + lag[None, :]), storms["station"][:, None]]
    sim = (torch.clamp(window[:, 1:] - window[:, :1], min=0.0).sum(1) / storms["pw"]).numpy()
    s = storms["station"].numpy()
    ep = pd.DataFrame(dict(station=s, held=D["held"][s], obs=np.maximum(storms["co"].numpy(), 1e-3), sim=np.maximum(sim, 1e-3)))
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    tab = ep.groupby(["station", "held"]).agg(n=("obs", "size"), obs=("obs", gm), sim=("sim", gm)).reset_index()
    tab = tab[tab.n >= 8]
    tab["rapport"] = tab.sim / tab.obs
    tab["id"] = [D["ids"][i] for i in tab.station]
    tab["territoire"] = tab.id.str.split(":").str[0]
    print(f"Orages d'été, {str(D['dates'][i0])[:10]} à {str(D['dates'][end - 1])[:10]}, époque {args.epoch}, pli {args.fold} ; part ruisselée sur 7 jours, moyenne géométrique par station")
    for held, g in tab.groupby("held"):
        print(f"{'écartées' if held else 'entraînement'} : {len(g)} stations ; part observée médiane {g.obs.median():.3f}, simulée {g.sim.median():.3f} ; rapport médian {g.rapport.median():.2f}, quartiles {g.rapport.quantile(0.25):.2f} et {g.rapport.quantile(0.75):.2f} ; au-dessus de 1,5 : {int((g.rapport > 1.5).sum())}")
    print(tab.groupby(["held", "territoire"]).agg(stations=("rapport", "size"), rapport_median=("rapport", "median"), part_observee=("obs", "median")).round(3).to_string())
    print(tab[tab.held].sort_values("rapport", ascending=False)[["id", "n", "obs", "sim", "rapport"]].round(3).head(15).to_string(index=False))
    tab.to_csv(Path(args.run) / f"orages-stations-e{args.epoch:02d}.csv", index=False)


if __name__ == "__main__":
    main()
