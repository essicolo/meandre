"""Juge les modèles du banc des architectures sur 2019-2021 : perte de débit de meandre, KGE, volumes de saison et réponse aux orages, séparément pour les stations écartées de l'entraînement et les autres.

Lit `runs/<nom>_*/test/model_epoch005/test_results.p` (sortie de `nh-run evaluate`), le débit spécifique observé et simulé en mm/j. La perte est celle de la validation du modèle de graphe (`fit_basins.validation_table`, sept termes, seuil des pointes au quantile 0,75 des débits observés d'entraînement). Les orages suivent la définition de la cible auxiliaire (`fit_hillslope.storm_targets`) sur la pluie du bassin du jeu. Écrit `classement.csv`.

    python evaluate_nh.py nh-data runs/ classement.csv [series-eNN.npz du modèle de graphe ...]

Les séries du modèle de graphe sont jugées sur les mêmes stations et la même période ; un modèle de graphe entraîné sur toutes les stations a vu les stations « écartées ».
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "learned-column"))
sys.path.insert(0, str(ROOT / "experiments" / "water-table-column"))
from fit_basins import validation_table  # noqa: E402
from fit_hillslope import storm_targets  # noqa: E402


def kge(o, s):
    ok = np.isfinite(o) & np.isfinite(s)
    o, s = o[ok], s[ok]
    if o.size < 100:
        return np.nan
    r = np.corrcoef(o, s)[0, 1]
    return 1.0 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def score(name, d, obs, sim, basins, held, series, thresholds):
    tab = validation_table(torch.tensor(obs), torch.tensor(np.nan_to_num(sim)), torch.tensor(d.dayofyear.to_numpy()), thresholds, basins)
    loss = tab.sum(axis=1)
    p = np.stack([series[b].precipitation_mm.sel(date=d).values for b in basins], 1).astype(np.float64)
    storms = storm_targets({"dates": d.values, "apport": p, "q_obs": obs}, np.arange(len(d)), np.ones(len(basins)), basins)
    q = torch.tensor(np.nan_to_num(sim))
    lag = torch.arange(8)
    window = q[(storms["t"][:, None] - 1 + lag[None, :]), storms["station"][:, None]]
    cs = (torch.clamp(window[:, 1:] - window[:, :1], min=0.0).sum(1) / storms["pw"]).numpy()
    ep = pd.DataFrame(dict(station=storms["station"].numpy(), obs=np.maximum(storms["co"].numpy(), 1e-3), sim=np.maximum(cs, 1e-3)))
    ep["held"] = [basins[i] in held for i in ep.station]
    month = d.month.to_numpy()
    rows = []
    for group, mask in (("ecartees", np.array([b in held for b in basins])), ("entrainement", np.array([b not in held for b in basins]))):
        ok = np.isfinite(obs[:, mask])
        vol = {}
        for m in (9, 10, 1, 7):
            sel = month == m
            o_ = np.where(ok[sel], obs[sel][:, mask], 0).sum(0)
            s_ = np.where(ok[sel], sim[sel][:, mask], 0).sum(0)
            vol[f"volume_mois_{m}"] = float(np.median(s_[o_ > 0] / o_[o_ > 0]))
        e = ep[ep.held == (group == "ecartees")]
        rows.append(dict(modele=name, stations=group, n=int(mask.sum()), perte_mediane=float(loss[mask].median()), perte_moyenne=float(loss[mask].mean()), kge_median=float(np.nanmedian([kge(obs[:, i], sim[:, i]) for i in np.flatnonzero(mask)])), orages_rapport=float(np.exp(np.log(e.sim).mean() - np.log(e.obs).mean())), **vol, **{f"terme_{k}": float(v) for k, v in tab[mask].median().items()}))
    return rows


def main(data_dir, runs_dir, out, *graph_series):
    data_dir = Path(data_dir)
    basins = (data_dir / "all.txt").read_text().split()
    held = set((data_dir / "held.txt").read_text().split())
    series = {b: xr.open_dataset(data_dir / "time_series" / f"{b}.nc") for b in basins}
    attributes = pd.read_csv(data_dir / "attributes" / "attributes.csv", index_col="gauge_id")
    dates = pd.DatetimeIndex(series[basins[0]].date.values)
    train = (dates >= "2001-01-01") & (dates <= "2018-12-31")
    thresholds = torch.tensor([float(np.nanquantile(series[b].qobs_mm.values[train], 0.75)) for b in basins])
    rows = []
    for run in sorted(Path(runs_dir).glob("*_*")):
        results = sorted(run.glob("test/model_epoch*/test_results.p"))
        if not results:
            continue
        res = pickle.load(open(results[-1], "rb"))
        d = pd.DatetimeIndex(res[basins[0]]["1D"]["xr"].date.values)
        obs = np.stack([res[b]["1D"]["xr"]["qobs_mm_obs"].values[:, -1] for b in basins], 1).astype(np.float64)
        sim = np.stack([res[b]["1D"]["xr"]["qobs_mm_sim"].values[:, -1] for b in basins], 1).astype(np.float64)
        rows += score(run.name.rsplit("_", 2)[0], d, obs, sim, basins, held, series, thresholds)
    for path in graph_series:  # séries de validation du modèle de graphe (m³/s), ramenées en mm/j par l'aire du jeu
        z = np.load(path, allow_pickle=True)
        ids = [str(s).replace(":", "_") for s in z["station_ids"]]
        d_all = pd.DatetimeIndex(z["dates"])
        keep = (d_all >= "2019-01-01") & (d_all <= "2021-12-31")
        col = [ids.index(b) for b in basins]
        area = np.array([float(np.exp(attributes.loc[b, "log_area_km2"])) for b in basins])
        obs = z["q_obs"][keep][:, col].astype(np.float64) * 86.4 / area
        sim = z["q_sim"][keep][:, col].astype(np.float64) * 86.4 / area
        rows += score("graphe:" + Path(path).parent.name + ":" + Path(path).stem, d_all[keep], obs, sim, basins, held, series, thresholds)
    out_tab = pd.DataFrame(rows).sort_values(["stations", "perte_mediane"])
    out_tab.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out_tab[["modele", "stations", "n", "perte_mediane", "kge_median", "orages_rapport", "volume_mois_9", "volume_mois_10", "volume_mois_1", "volume_mois_7"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
