"""Les orages d'été de la cible sont-ils vus par le forçage journalier ? Épreuve sur les épisodes observés, sans simulation nouvelle.

Si la pluie journalière du forçage place mal les orages convectifs (pluie étalée sur des bassins où elle n'est pas tombée, ou manquée), les épisodes sans réponse observée doivent être plus fréquents en juin-août qu'en septembre-octobre, où la pluie est surtout frontale, et plus fréquents sur les petits bassins que sur les grands ; le rapport simulé sur observé doit suivre le même ordre. Si les épisodes répondent autant dans tous les groupes, l'excès simulé n'est pas un artefact du forçage. On lit aussi, dans chaque station, la corrélation de rang entre la pluie de l'épisode et la réponse observée : une pluie aveugle à l'orage ne la prédit pas.

    python experiments/graph-gru/storm_forcing_check.py config.toml runs/pli-2-cellule --fold 2 --epoch 10 --data-root ...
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

NO_RESPONSE = 0.002  # part ruisselée observée sous laquelle l'épisode n'a pas fait monter la rivière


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
    area = D["g"]["area_km2_physical"][st["station_idx"]]
    to_m3s = area / 86.4
    p_basin = tg.basin_precip(D)[:end]
    storms = tg.storm_targets({"dates": D["dates"][:end], "apport": p_basin, "q_obs": z["q_obs"].astype(np.float64)}, np.arange(i0, end), to_m3s, D["ids"])
    q = torch.tensor(z["q_sim"][i0:end].astype(np.float64) / to_m3s)  # jours des épisodes comptés depuis le début de la période
    lag = torch.arange(8)
    window = q[(storms["t"][:, None] - 1 + lag[None, :]), storms["station"][:, None]]
    sim = (torch.clamp(window[:, 1:] - window[:, :1], min=0.0).sum(1) / storms["pw"]).numpy()
    s = storms["station"].numpy()
    month = pd.DatetimeIndex(D["dates"][i0:end])[storms["t"].numpy()].month
    ep = pd.DataFrame(dict(station=s, held=D["held"][s], pw=storms["pw"].numpy(), obs=storms["co"].numpy(), sim=sim, area=area[s]))
    ep["saison"] = np.where(np.isin(month, [6, 7, 8]), "juin-août", "sept-oct")
    ep["aire"] = pd.cut(ep.area, [0, 300, 1500, np.inf], labels=["moins de 300 km²", "300 à 1500 km²", "plus de 1500 km²"])
    ep["sans_reponse"] = ep.obs < NO_RESPONSE
    gm = lambda x: float(np.exp(np.log(np.maximum(x, 1e-3)).mean()))  # noqa: E731
    print(f"{len(ep)} épisodes d'orage, {str(D['dates'][i0])[:10]} à {str(D['dates'][end - 1])[:10]}, époque {args.epoch}, pli {args.fold}")
    for key in ("saison", "aire"):
        tab = ep.groupby(["held", key], observed=True).agg(episodes=("obs", "size"), sans_reponse=("sans_reponse", "mean"), part_observee=("obs", gm), part_simulee=("sim", gm))
        tab["rapport"] = tab.part_simulee / tab.part_observee
        print(tab.round(3).to_string())
    rho = []
    for k, g in ep.groupby("station"):
        if len(g) >= 15:
            rho.append(dict(station=k, held=bool(g.held.iloc[0]), rho_obs=g.pw.rank().corr(g.obs.rank()), rho_sim=g.pw.rank().corr(g.sim.rank())))
    rho = pd.DataFrame(rho)
    print("corrélation de rang, dans chaque station d'au moins 15 épisodes, entre la pluie de l'épisode et la part ruisselée (médiane) :")
    print(rho.groupby("held")[["rho_obs", "rho_sim"]].median().round(2).to_string())
    ep.to_csv(Path(args.run) / f"orages-episodes-e{args.epoch:02d}.csv", index=False)


if __name__ == "__main__":
    main()
