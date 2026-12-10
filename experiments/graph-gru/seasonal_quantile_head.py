"""Têtes de quantiles du modèle de graphe, ajustées sur les stations apprises ou sur les stations jamais vues, et jugées entre elles sur la même période.

La tête de `quantile_head.py` lit les attributs du tronçon de la station et le débit simulé du jour. Ici, chaque tête déclarée dans la section `[head.variants]` de la recette TOML lit en plus des entrées qui varient d'un jour à l'autre, d'où une ligne par jour et par station :
- `season` : sinus et cosinus du jour de l'année ;
- `trend` : tendance du débit simulé, écart des logarithmes sur les décalages `trend_lags` ;
- `weather` : météo du bassin (`--weather`, sortie de `basin_weather.py`), précipitation cumulée sur les fenêtres `precip_windows_days`, précipitation tombée sous 0 °C sur `snow_window_days` (neige accumulée), température moyenne sur `temperature_window_days`, degrés-jours positifs moyens sur `melt_window_days` (fonte).
La tendance et la météo sont centrées et réduites sur la période d'ajustement. Écarts monotones, débits divisés par le débit moyen observé de la station sur la période d'entraînement, perte de quantiles.

Avec `free_median = true`, chaque tête déplace aussi sa médiane : médiane = débit simulé × exp(a·x), a linéaire en toutes les entrées et nul au départ, apprise par la perte de quantiles au niveau 0,5. Le débit simulé déterministe n'est pas modifié ; seule l'enveloppe se recentre. La perte des sept quantiles, médiane comprise, compare les têtes à médiane fixe et libre sur la même mesure.

Deux usages :
- `--mode seen` : ajustement sur toutes les stations de la série, période d'entraînement ; jugement sur les mêmes stations, période de validation. C'est l'enveloppe des stations jaugées.
- `--mode unseen` : chaque station prend la série du pli où elle est écartée (`--cross-fold series validation.csv`, colonne `ecartee`) ; ajustement sur ces stations, période d'entraînement ; jugement sur les mêmes, période de validation. C'est l'enveloppe d'un tronçon non jaugé.

Le jugement donne la part des observations dans chacun des huit intervalles délimités par les sept quantiles, pour toute l'année et par saison, et la perte de quantiles. Avec `--apply series.npz [...]`, chaque tête qui lit au moins une entrée du jour s'applique à la période `apply_start` à `apply_end` de la recette ; ses écarts au débit simulé sont écrits comme `apply_quantile_head.py`, avec la médiane ; avec plusieurs séries, le nom de chaque sortie porte celui de sa série.

Usage : seasonal_quantile_head.py config tete.toml series.npz out_dir --mode seen|unseen [--cross-fold series validation.csv] [--data-root R] [--weather basin_weather.npz] [--apply series.npz ...]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meandre.training.loss import quantile_loss  # noqa: E402
from meandre.utils.quantile_head import QuantileHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("head_recipe")
ap.add_argument("series")
ap.add_argument("out_dir")
ap.add_argument("--mode", choices=["seen", "unseen"], required=True)
ap.add_argument("--cross-fold", nargs=2, default=None)
ap.add_argument("--data-root", default="")
ap.add_argument("--apply", nargs="*", default=[])
ap.add_argument("--weather", default="")
args = ap.parse_args()
hc = tomllib.loads(Path(args.head_recipe).read_text(encoding="utf-8"))["head"]
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
qc, p = cfg["quantile"], cfg["period"]
root = Path(args.data_root or cfg["data"]["root"])
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
taus = list(qc["taus"])
SEASONS = {"déc-mars": (12, 1, 2, 3), "avr-juin": (4, 5, 6), "juil-nov": (7, 8, 9, 10, 11)}

st = np.load(root / "stations.npz", allow_pickle=True)
ids = [str(s) for s in st["station_ids"]]
static = np.load(root / "static.npy").astype(np.float64)
mean, std = static.mean(0), static.std(0) + 1e-6
x_st = ((static[st["station_idx"]] - mean) / std).astype(np.float32)
z = np.load(args.series, allow_pickle=True)
assert [str(s) for s in z["station_ids"]] == ids
d = pd.DatetimeIndex(z["dates"])
q_obs, q_sim = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
if args.mode == "unseen":
    assert args.cross_fold, "--cross-fold requis en mode unseen"
    zk = np.load(args.cross_fold[0], allow_pickle=True)
    assert [str(s) for s in zk["station_ids"]] == ids and np.array_equal(zk["dates"], z["dates"])
    held = pd.read_csv(args.cross_fold[1], index_col=0)["ecartee"].astype(bool).reindex(ids).to_numpy()
    q_sim = np.where(held[None, :], zk["q_sim"].astype(np.float64), np.nan)
    stations_used = held
else:
    stations_used = np.ones(len(ids), bool)
train = np.asarray((d >= p["train_start"]) & (d <= p["train_end"]))
val = np.asarray((d >= p["val_start"]) & (d <= p["val_end"]))
scale = np.nanmean(np.where(train[:, None], q_obs, np.nan), axis=0)
scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)


def rolling_sum(a, w):
    """Somme glissante sur les w derniers jours, jour courant compris, axe 0."""
    c = np.cumsum(a, axis=0)
    c[w:] = c[w:] - c[:-w].copy()
    return c


if args.weather:
    zw = np.load(args.weather, allow_pickle=True)
    w_ids = [str(s) for s in zw["station_ids"]]
    w_cols = [w_ids.index(s) for s in ids]
    w_dates = pd.DatetimeIndex(zw["dates"])
    precip, temp = zw["precip_mm"][:, w_cols].astype(np.float64), zw["temperature_c"][:, w_cols].astype(np.float64)
    weather_full = np.stack([np.log1p(rolling_sum(precip, int(w))) for w in hc["precip_windows_days"]] + [np.log1p(rolling_sum(precip * (temp < 0), hc["snow_window_days"])), rolling_sum(temp, hc["temperature_window_days"]) / hc["temperature_window_days"], rolling_sum(np.maximum(temp, 0), hc["melt_window_days"]) / hc["melt_window_days"]], axis=2)


def dynamic(dates, sim, groups):
    """Entrées qui varient d'un jour à l'autre, (jours, stations, F) : saison, puis tendance et météo selon les groupes."""
    parts = []
    if "season" in groups:
        angle = 2 * np.pi * dates.dayofyear.to_numpy() / hc["days_per_year"]
        parts.append(np.repeat(np.stack([np.sin(angle), np.cos(angle)], axis=1)[:, None, :], sim.shape[1], axis=1))
    if "trend" in groups:
        log_mu = np.log(np.maximum(sim / scale, 0) + hc["log_floor"])
        for lag in hc["trend_lags"]:
            delta = np.zeros_like(log_mu)
            delta[lag:] = log_mu[lag:] - log_mu[:-lag]
            parts.append(np.nan_to_num(delta)[..., None])
    if "weather" in groups:
        at = w_dates.get_indexer(dates)
        assert (at >= 0).all(), "la météo de bassin ne couvre pas la série"
        parts.append(weather_full[at])
    return np.concatenate(parts, axis=2).astype(np.float32) if parts else np.zeros((len(dates), sim.shape[1], 0), np.float32)


def rows(window, mask_st, dyn, sim, obs, dates):
    """Lignes (jour, station) finies : attributs, entrées du jour, débit simulé et observé réduits, mois."""
    t_idx, s_idx = np.nonzero(window[:, None] & mask_st[None, :] & np.isfinite(sim) & np.isfinite(obs))
    return x_st[s_idx], dyn[t_idx, s_idx], (sim[t_idx, s_idx] / scale[s_idx]).astype(np.float32), (obs[t_idx, s_idx] / scale[s_idx]).astype(np.float32), dates[t_idx].month.to_numpy()


VARIANTS = {name: tuple(groups) for name, groups in hc["variants"].items()}
assert args.weather or not any("weather" in g_ for g_ in VARIANTS.values()), "une tête lit la météo : --weather requis"
taus_t = torch.tensor(taus, dtype=torch.float32, device=device)
expected = np.diff(np.concatenate([[0.0], [t for t in taus if t < 0.5], [0.5], [t for t in taus if t > 0.5], [1.0]]))
labels = ["sous q05", "q05-q10", "q10-q25", "q25-q50", "q50-q75", "q75-q90", "q90-q95", "sur q95"]
n_low = sum(t < 0.5 for t in taus)
taus_all = torch.tensor(sorted(taus + [0.5]), dtype=torch.float32, device=device)


def predict(head, shift, x, mu):
    """Médiane et sept quantiles, médiane comprise, (lignes,) et (lignes, 7) ; la médiane vaut le débit simulé sauf avec `free_median`."""
    med = mu * torch.exp(shift(x)[:, 0]) if hc["free_median"] else mu
    q = med[None, :, None] + head(x, med[None, :])
    return med, torch.cat([q[0, :, :n_low], med[:, None], q[0, :, n_low:]], dim=1)


report, heads = [], {}
for k_variant, (name, groups) in enumerate(VARIANTS.items()):
    dyn = dynamic(d, q_sim, groups)
    fit = rows(train, stations_used, dyn, q_sim, q_obs, d)
    judge = rows(val, stations_used, dyn, q_sim, q_obs, d)
    n_season = 2 if "season" in groups else 0
    # Centrage et réduction des entrées de tendance et de météo sur l'ajustement ; la saison reste en sinus et cosinus.
    dyn_mean = np.zeros(dyn.shape[2], np.float32)
    dyn_std = np.ones(dyn.shape[2], np.float32)
    dyn_mean[n_season:], dyn_std[n_season:] = fit[1][:, n_season:].mean(0), fit[1][:, n_season:].std(0) + 1e-6
    if k_variant == 0:
        print(f"mode {args.mode} : ajustement {len(fit[2])} jours-stations ({p['train_start']} à {p['train_end']}), jugement {len(judge[2])} ({p['val_start']} à {p['val_end']}), {int(stations_used.sum())} stations")
    torch.manual_seed(cfg["training"]["seed"])
    head = QuantileHead(n_spatial_params=x_st.shape[1] + dyn.shape[2], hidden=qc["hidden"], taus=tuple(taus)).to(device)
    shift = torch.nn.Linear(x_st.shape[1] + dyn.shape[2], 1).to(device)
    torch.nn.init.zeros_(shift.weight)
    torch.nn.init.zeros_(shift.bias)
    opt = torch.optim.Adam(list(head.parameters()) + (list(shift.parameters()) if hc["free_median"] else []), lr=qc["lr"])
    xf = torch.tensor(np.concatenate([fit[0], (fit[1] - dyn_mean) / dyn_std], axis=1), device=device)
    muf, yf = torch.tensor(fit[2], device=device), torch.tensor(fit[3], device=device)
    for it in range(qc["iterations"]):
        med, q = predict(head, shift, xf, muf)
        loss = quantile_loss(yf, q, taus_all) if hc["free_median"] else quantile_loss(yf, q[:, [k for k in range(len(taus) + 1) if k != n_low]], taus_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        xj = torch.tensor(np.concatenate([judge[0], (judge[1] - dyn_mean) / dyn_std], axis=1), device=device)
        muj, yj = torch.tensor(judge[2], device=device), torch.tensor(judge[3], device=device)
        med, qj = predict(head, shift, xj, muj)
        judge_loss = float(quantile_loss(yj, qj[:, [k for k in range(len(taus) + 1) if k != n_low]], taus_t))
        judge_loss_7 = float(quantile_loss(yj, qj, taus_all))
        shift_mean = float(torch.log(med / muj.clamp(min=1e-9)).mean()) if hc["free_median"] else 0.0
        qj = qj.cpu().numpy()
    y = judge[3]
    for season, months in {"année": tuple(range(1, 13)), **SEASONS}.items():
        m = np.isin(judge[4], months)
        rank = (y[m, None] > qj[m]).sum(axis=1)  # 0 : sous q05 ; 7 : au-dessus de q95
        share = np.bincount(rank, minlength=8) / m.sum()
        report.append({"tete": name, "saison": season, "jours": int(m.sum()), **{lab: round(100 * s, 1) for lab, s in zip(labels, share)}, "ecart_absolu_moyen": round(float(100 * np.abs(share - expected).mean()), 2), "dans_90": round(100 * float(((y[m] > qj[m, 0]) & (y[m] < qj[m, -1])).mean()), 1), "perte_quantiles": round(judge_loss, 4) if season == "année" else None, "perte_7_quantiles": round(judge_loss_7, 4) if season == "année" else None, "decalage_median_log": round(shift_mean, 4) if season == "année" else None})
    heads[name] = (head, shift, groups, dyn_mean, dyn_std)
    torch.save({"state_dict": head.state_dict(), "median_shift": shift.state_dict() if hc["free_median"] else None, "static_mean": mean, "static_std": std, "taus": taus, "hidden": qc["hidden"], "groups": list(groups), "dynamic_mean": dyn_mean, "dynamic_std": dyn_std, "recipe": hc}, out / f"tete-{args.mode}-{name}.pt")
table = pd.DataFrame(report)
print("Part des observations de la période de jugement dans chaque intervalle entre quantiles (attendu : " + ", ".join(f"{100 * e:g}" for e in expected) + " %), écart absolu moyen à l'attendu, part dans l'intervalle à 90 %, perte de quantiles")
print(table.to_string(index=False))
table.to_csv(out / f"jugement-{args.mode}.csv", index=False)

for apply_path in args.apply:
    za = np.load(apply_path, allow_pickle=True)
    assert [str(s) for s in za["station_ids"]] == ids
    da = pd.DatetimeIndex(za["dates"])
    window = np.asarray((da >= hc["apply_start"]) & (da <= hc["apply_end"]))
    sim_a = za["q_sim"].astype(np.float64)
    for name, (head, shift, groups, dyn_mean, dyn_std) in heads.items():
        if not groups:
            continue
        dyn = (dynamic(da, sim_a, groups)[window] - dyn_mean) / dyn_std
        x = np.concatenate([np.repeat(x_st[None], window.sum(), axis=0), dyn], axis=2).reshape(-1, x_st.shape[1] + dyn.shape[2]).astype(np.float32)
        mu = np.nan_to_num(sim_a[window] / scale).astype(np.float32).reshape(-1)
        with torch.no_grad():
            med, q7 = predict(head, shift, torch.tensor(x, device=device), torch.tensor(mu, device=device))
            # Écarts des six quantiles au débit simulé, comme `apply_quantile_head.py` : avec la médiane libre, ils portent aussi son déplacement.
            offsets = (q7[:, [k for k in range(len(taus) + 1) if k != n_low]] - torch.tensor(mu, device=device)[:, None]).cpu().numpy().reshape(window.sum(), len(ids), len(taus)) * scale[None, :, None]
            median = (med.cpu().numpy().reshape(window.sum(), len(ids)) * scale[None, :]).astype(np.float32)
        suffix = f"-{Path(apply_path).stem}" if len(args.apply) > 1 else ""
        target = out / f"stations-quantiles-{args.mode}-{name}-{hc['apply_start'][:4]}-{hc['apply_end'][:4]}{suffix}.npz"
        np.savez_compressed(target, dates=za["dates"][window], station_ids=np.array(ids), q_sim=za["q_sim"][window], q_obs=za["q_obs"][window], q_quantiles=offsets.astype(np.float32), q_median=median, taus=np.array(taus))
        print(f"{target} : {window.sum()} jours, {len(ids)} stations, tête {name}")
