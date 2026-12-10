"""Séries de débit cohérentes tirées de l'enveloppe de la tête de quantiles, jugées sur le minimum estival sur 7 jours et le maximum annuel.

Les quantiles d'un jour ne donnent pas la loi d'une grandeur qui s'étend sur plusieurs jours, comme le minimum du débit moyen sur 7 jours : il faut des séries dont les erreurs se suivent dans le temps et se répondent d'une station à l'autre. Chaque débit se lit en score normal dans l'enveloppe de sa journée : le logarithme des sept quantiles (médiane comprise) est relié linéairement par morceaux aux quantiles normaux de leurs niveaux, prolongé au-delà des extrêmes par les pentes des segments extérieurs. Le score de l'observé, z, vaut 0 à la médiane et ±1,645 aux quantiles 0,05 et 0,95.

Un score au-delà de ±`score_clip` (débit presque nul ou valeur aberrante, hors de toute enveloppe) est borné à cette valeur avant d'être emprunté : prolongé dans l'enveloppe d'une autre station, il donnerait un débit sans limite. Les diagnostics portent sur les scores non bornés.

Diagnostics : autocorrélation de z par station aux décalages `acf_lags_days`, corrélation entre stations au même jour selon la distance, part des jours manquants.

Générateurs, pour chaque année de `target_years` :
- `independent` : scores normaux indépendants d'un jour et d'une station à l'autre ;
- `schaake_<nom>` : un membre par année de l'ensemble de sources `<nom>` de `[coherent.sources]`, l'année jugée toujours exclue ; le membre prend les scores observés de cette année au même jour de l'année et à la même station (réordonnancement de Schaake), ce qui garde la dépendance dans le temps et entre stations, part annuelle comprise ; un score manquant est pris à une autre année source tirée au hasard qui l'a, sinon tiré indépendant ;
- `schaake_<nom>_nearest`, pour les ensembles listés dans `borrow_from_nearest` : mêmes membres, mais chaque station prend les scores de la station la plus proche, comme le ferait un tronçon non jaugé.
Les tirages indépendants ont autant de membres que le premier ensemble de sources. Le jugement donne, sur les années-stations dont l'été (`summer_months`) est mesuré à `min_summer_share` au moins, le rang du minimum observé du débit moyen sur 7 jours parmi les membres, la part hors des membres (attendu 2/(m + 1)) et le CRPS divisé par le débit moyen observé ; de même pour le maximum journalier de l'année quand l'année est mesurée à `min_year_share`.

Usage : coherent_series.py recette.toml stations-quantiles.npz racine-donnees out_dir
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["coherent"]
z_in = np.load(sys.argv[2], allow_pickle=True)
out = Path(sys.argv[4])
data_root = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(rc["seed"])
dates = pd.DatetimeIndex(z_in["dates"])
ids = [str(s) for s in z_in["station_ids"]]
obs, sim = z_in["q_obs"].astype(np.float64), z_in["q_sim"].astype(np.float64)
taus = np.asarray(z_in["taus"], np.float64)
n_low = int((taus < 0.5).sum())
quant = sim[..., None] + z_in["q_quantiles"].astype(np.float64)
log_q = np.log(np.concatenate([quant[..., :n_low], sim[..., None], quant[..., n_low:]], axis=2))  # (jours, stations, 7)
z_knots = norm.ppf(np.sort(np.concatenate([taus, [0.5]])))
n_seg = len(z_knots) - 1
valid_q = np.all(np.isfinite(log_q), axis=2) & np.all(np.diff(log_q, axis=2) > 0, axis=2)


def to_score(log_value):
    """Score normal d'un logarithme de débit dans l'enveloppe de chaque jour, (jours, stations)."""
    idx = np.clip((log_q < log_value[..., None]).sum(2) - 1, 0, n_seg - 1)
    lo = np.take_along_axis(log_q, idx[..., None], 2)[..., 0]
    hi = np.take_along_axis(log_q, idx[..., None] + 1, 2)[..., 0]
    return z_knots[idx] + (log_value - lo) / (hi - lo) * (z_knots[idx + 1] - z_knots[idx])


def to_flow(score, rows):
    """Débit de scores normaux (membres, jours, stations) dans l'enveloppe des jours `rows`."""
    idx = np.clip(np.searchsorted(z_knots, score) - 1, 0, n_seg - 1)
    lq = np.broadcast_to(log_q[rows][None], score.shape + (len(z_knots),))
    lo = np.take_along_axis(lq, idx[..., None], -1)[..., 0]
    hi = np.take_along_axis(lq, idx[..., None] + 1, -1)[..., 0]
    w = (score - z_knots[idx]) / (z_knots[idx + 1] - z_knots[idx])
    return np.exp(lo + w * (hi - lo))


ok_obs = np.isfinite(obs) & (obs > 0) & valid_q
score = np.full(obs.shape, np.nan)
with np.errstate(invalid="ignore", divide="ignore"):
    score[ok_obs] = to_score(np.log(np.where(ok_obs, obs, 1.0)))[ok_obs]
n_clipped = int((np.abs(score) > rc["score_clip"]).sum())
print(f"Scores bornés à ±{rc['score_clip']} : {n_clipped} jours-stations sur {int(np.isfinite(score).sum())}")
raw_score = score.copy()
score = np.clip(score, -rc["score_clip"], rc["score_clip"])

# Diagnostics de dépendance.
diag = []
for label, years in (("diagnostic", rc["diagnostic_years"]), ("cibles", rc["target_years"])):
    m = np.isin(dates.year, np.arange(years[0], years[1] + 1))
    zz = raw_score[m]
    row = {"annees": label, "part_manquante": round(float(np.isnan(zz).mean()), 3), "moyenne_z": round(float(np.nanmean(zz)), 3), "ecart_type_z": round(float(np.nanstd(zz)), 3), "ecart_type_robuste_z": round(float(np.subtract(*np.nanpercentile(zz, [75, 25])) / 1.349), 3), "part_hors_4": round(float(np.nanmean(np.abs(zz) > 4)), 4), "z_min": round(float(np.nanmin(zz)), 1), "z_max": round(float(np.nanmax(zz)), 1)}
    for lag in rc["acf_lags_days"]:
        a, b = zz[:-lag], zz[lag:]
        both = np.isfinite(a) & np.isfinite(b)
        row[f"acf_{lag}j"] = round(float(np.corrcoef(a[both], b[both])[0, 1]), 3)
    diag.append(row)
diag = pd.DataFrame(diag)
print("Scores normaux des débits observés dans l'enveloppe de la tête (attendu : moyenne 0, écart-type 1)")
print(diag.to_string(index=False))
diag.to_csv(out / "dependance.csv", index=False)
zs = score[np.isin(dates.year, np.arange(rc["diagnostic_years"][0], rc["diagnostic_years"][1] + 1))]
pairs = []
graph = np.load(data_root / "graph.npz")
stations = np.load(data_root / "stations.npz", allow_pickle=True)
assert [str(s_) for s_ in stations["station_ids"]] == ids
lon, lat = graph["lon"][stations["station_idx"]], graph["lat"][stations["station_idx"]]
dist_km = 6371.0 * np.hypot(np.radians(lon[None, :] - lon[:, None]) * np.cos(np.radians(0.5 * (lat[:, None] + lat[None, :]))), np.radians(lat[None, :] - lat[:, None]))
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        both = np.isfinite(zs[:, i]) & np.isfinite(zs[:, j])
        if both.sum() >= rc["min_pair_days"]:
            pairs.append((dist_km[i, j], np.corrcoef(zs[both, i], zs[both, j])[0, 1]))
pairs = pd.DataFrame(pairs, columns=["distance_km", "correlation"])
pairs["classe_km"] = pd.cut(pairs["distance_km"], rc["distance_breaks_km"])
print("Corrélation des scores entre stations au même jour, par distance (années de diagnostic)")
print(pairs.groupby("classe_km", observed=True)["correlation"].describe()[["count", "50%", "25%", "75%"]].round(3).to_string())
pairs.to_csv(out / "correlation-distance.csv", index=False)
# Station la plus proche de chacune, pour l'emprunt des scores.
nearest = np.argmin(np.where(np.eye(len(ids), dtype=bool), np.inf, dist_km), axis=1)
nearest_km = dist_km[np.arange(len(ids)), nearest]
print(f"Distance à la station la plus proche : médiane {np.median(nearest_km):.1f} km, quartiles {np.percentile(nearest_km, 25):.1f} et {np.percentile(nearest_km, 75):.1f} km")
pd.DataFrame({"station": ids, "voisine": [ids[k] for k in nearest], "distance_km": nearest_km.round(1)}).to_csv(out / "voisines.csv", index=False)

# Générateurs et jugement.
doy = np.minimum(dates.dayofyear.to_numpy(), 365)
summer = np.isin(dates.month, rc["summer_months"])
scale_mask = np.isin(dates.year, np.arange(rc["scale_years"][0], rc["scale_years"][1] + 1))
scale = np.nanmean(np.where(scale_mask[:, None], obs, np.nan), axis=0)


def source_scores(years, t_doy):
    """Scores observés des années `years` aux jours de l'année `t_doy`, (années, jours, stations)."""
    src = np.full((len(years), len(t_doy), len(ids)), np.nan)
    for k, y in enumerate(years):
        y_rows = np.flatnonzero(dates.year == y)
        at = {d_: r_ for d_, r_ in zip(doy[y_rows], y_rows)}
        src[k] = score[[at.get(d_, y_rows[-1]) for d_ in t_doy]]
    return src


def fill_missing(src):
    """Score manquant pris à une autre année source tirée au hasard, sinon tiré indépendant."""
    filled = src.copy()
    for k in range(len(src)):
        miss = np.isnan(filled[k])
        if miss.any():
            other = rng.integers(0, len(src), size=miss.sum())
            pick = src[other, np.nonzero(miss)[0], np.nonzero(miss)[1]]
            filled[k][miss] = np.where(np.isnan(pick), rng.standard_normal(miss.sum()), pick)
    return filled


def q7min(series, mask):
    """Minimum du débit moyen sur 7 jours consécutifs, tous mesurés, sur les jours `mask` (axe des jours avant-dernier) ; NaN sans fenêtre complète."""
    sub = series[..., mask, :]
    present = np.isfinite(sub)
    c = np.cumsum(np.where(present, sub, 0.0), axis=-2)
    n = np.cumsum(present, axis=-2)
    pad = lambda a: np.concatenate([np.zeros_like(a[..., :1, :]), a[..., :-7, :]], axis=-2)
    roll = (c[..., 6:, :] - pad(c)) / 7.0
    complete = (n[..., 6:, :] - pad(n)) == 7
    with np.errstate(invalid="ignore"):
        return np.where(complete.any(axis=-2), np.where(complete, roll, np.inf).min(axis=-2), np.nan)


rows = []
for year in range(rc["target_years"][0], rc["target_years"][1] + 1):
    t_rows = np.flatnonzero(dates.year == year)
    t_doy = doy[t_rows]
    members = {}
    # Réordonnancement de Schaake : scores des années sources au même jour de l'année, l'année jugée exclue.
    for name, (y0, y1) in rc["sources"].items():
        src = source_scores([y for y in range(y0, y1 + 1) if y != year], t_doy)
        members[f"schaake_{name}"] = to_flow(fill_missing(src), t_rows)
        if name in rc["borrow_from_nearest"]:
            members[f"schaake_{name}_nearest"] = to_flow(fill_missing(src[:, :, nearest]), t_rows)
    first = next(iter(members.values()))
    members["independent"] = to_flow(rng.standard_normal(first.shape[:1] + (len(t_rows), len(ids))), t_rows)
    o = obs[t_rows]
    s_mask = summer[t_rows]
    summer_ok = np.isfinite(o[s_mask]).mean(0) >= rc["min_summer_share"]
    year_ok = np.isfinite(o).mean(0) >= rc["min_year_share"]
    o_filled = np.where(np.isfinite(o), o, np.nan)
    obs_q7 = q7min(o_filled, s_mask)
    obs_max = np.nanmax(np.where(np.isfinite(o_filled), o_filled, -np.inf), axis=0)
    det_q7, det_max = q7min(sim[t_rows], s_mask), sim[t_rows].max(axis=0)
    for name, ens in members.items():
        for quantity, ens_value, obs_value, keep in (("minimum estival sur 7 jours", q7min(ens, s_mask), obs_q7, summer_ok & np.isfinite(obs_q7)), ("maximum annuel", ens.max(axis=1), obs_max, year_ok)):
            for s in np.flatnonzero(keep & np.isfinite(scale)):
                e, y_ = ens_value[:, s] / scale[s], obs_value[s] / scale[s]
                crps = np.abs(e - y_).mean() - 0.5 * np.abs(e[:, None] - e[None, :]).mean()
                rows.append({"generateur": name, "grandeur": quantity, "annee": year, "station": ids[s], "rang": int((e < y_).sum()), "membres": len(e), "crps": crps, "deterministe": abs((det_q7[s] if quantity.startswith("minimum") else det_max[s]) / scale[s] - y_)})
table = pd.DataFrame(rows)
table.to_csv(out / "rangs.csv", index=False)
summary = []
for (gen, qty), g in table.groupby(["generateur", "grandeur"]):
    m = int(g["membres"].iloc[0])
    assert (g["membres"] == m).all(), f"{gen} : nombre de membres variable"
    share = np.bincount(g["rang"], minlength=m + 1) / len(g)
    summary.append({"generateur": gen, "grandeur": qty, "annees_stations": len(g), "sous_membres": round(100 * share[0], 1), "sur_membres": round(100 * share[-1], 1), "attendu_chaque_cote": round(100 / (m + 1), 1), "ecart_rangs": round(float(100 * np.abs(share - 1 / (m + 1)).mean()), 2), "crps": round(float(g["crps"].mean()), 4), "erreur_deterministe": round(float(g["deterministe"].abs().mean()), 4)})
summary = pd.DataFrame(summary)
print(f"Rang de l'observé parmi les membres, années {rc['target_years'][0]}-{rc['target_years'][1]}")
print(summary.to_string(index=False))
summary.to_csv(out / "jugement.csv", index=False)
