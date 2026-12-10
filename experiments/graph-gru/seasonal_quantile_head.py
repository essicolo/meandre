"""Tête de quantiles qui lit la saison, ajustée sur les stations apprises ou sur les stations jamais vues, et jugée contre la même tête sans saison.

La tête de `quantile_head.py` lit les attributs du tronçon de la station et le débit simulé du jour : elle ne sait pas en quelle saison elle est, si bien qu'elle ne peut pas élargir l'automne, où le débit simulé est trop bas, ni resserrer l'hiver. Ici, les entrées de la tête sont les attributs et, avec la saison, le sinus et le cosinus du jour de l'année ; ces entrées varient d'un jour à l'autre, d'où une ligne par jour et par station. Le reste est inchangé : médiane = débit simulé, écarts monotones, débits divisés par le débit moyen observé de la station sur la période d'entraînement, perte de quantiles.

Deux usages :
- `--mode seen` : ajustement sur toutes les stations de la série, période d'entraînement ; jugement sur les mêmes stations, période de validation. C'est l'enveloppe des stations jaugées.
- `--mode unseen` : chaque station prend la série du pli où elle est écartée (`--cross-fold series validation.csv`, colonne `ecartee`) ; ajustement sur ces stations, période d'entraînement ; jugement sur les mêmes, période de validation. C'est l'enveloppe d'un tronçon non jaugé.

Le jugement donne la part des observations dans chacun des sept intervalles entre quantiles et les deux extrêmes, pour toute l'année et par saison, et la perte de quantiles. Avec `--apply series.npz --start --end`, la tête retenue (avec saison) s'applique à une autre série et ses écarts sont écrits comme `apply_quantile_head.py`.

Usage : seasonal_quantile_head.py config series.npz out_dir --mode seen|unseen [--cross-fold series validation.csv] [--data-root R] [--apply series.npz --start AAAA-MM-JJ --end AAAA-MM-JJ]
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
ap.add_argument("series")
ap.add_argument("out_dir")
ap.add_argument("--mode", choices=["seen", "unseen"], required=True)
ap.add_argument("--cross-fold", nargs=2, default=None)
ap.add_argument("--data-root", default="")
ap.add_argument("--apply", default="")
ap.add_argument("--start", default="")
ap.add_argument("--end", default="")
ap.add_argument("--days-per-year", type=float, default=365.25)
args = ap.parse_args()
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


def rows(window, mask_st, dates, sim, obs):
    """Lignes (jour, station) finies : entrées sans saison, saison, débit simulé et observé réduits, mois."""
    t_idx, s_idx = np.nonzero(window[:, None] & mask_st[None, :] & np.isfinite(sim) & np.isfinite(obs))
    angle = 2 * np.pi * dates[t_idx].dayofyear.to_numpy() / args.days_per_year
    season = np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)
    return x_st[s_idx], season, (sim[t_idx, s_idx] / scale[s_idx]).astype(np.float32), (obs[t_idx, s_idx] / scale[s_idx]).astype(np.float32), dates[t_idx].month.to_numpy()


def inputs(x, season, with_season):
    return torch.tensor(np.concatenate([x, season], axis=1) if with_season else x, device=device)


fit = rows(train, stations_used, d, q_sim, q_obs)
judge = rows(val, stations_used, d, q_sim, q_obs)
print(f"mode {args.mode} : ajustement {len(fit[2])} jours-stations ({p['train_start']} à {p['train_end']}), jugement {len(judge[2])} ({p['val_start']} à {p['val_end']}), {int(stations_used.sum())} stations")
taus_t = torch.tensor(taus, dtype=torch.float32, device=device)
expected = np.diff(np.concatenate([[0.0], [t for t in taus if t < 0.5], [0.5], [t for t in taus if t > 0.5], [1.0]]))
labels = ["sous q05", "q05-q10", "q10-q25", "q25-q50", "q50-q75", "q75-q90", "q90-q95", "sur q95"]
report, heads = [], {}
for with_season in (False, True):
    torch.manual_seed(cfg["training"]["seed"])
    n_in = x_st.shape[1] + (2 if with_season else 0)
    head = QuantileHead(n_spatial_params=n_in, hidden=qc["hidden"], taus=tuple(taus)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=qc["lr"])
    xf, muf, yf = inputs(fit[0], fit[1], with_season), torch.tensor(fit[2], device=device), torch.tensor(fit[3], device=device)
    for it in range(qc["iterations"]):
        q = muf[None, :, None] + head(xf, muf[None, :])
        loss = quantile_loss(yf, q[0], taus_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        xj, muj, yj = inputs(judge[0], judge[1], with_season), torch.tensor(judge[2], device=device), torch.tensor(judge[3], device=device)
        qj = (muj[None, :, None] + head(xj, muj[None, :]))[0]
        judge_loss = float(quantile_loss(yj, qj, taus_t))
        qj = torch.cat([qj[:, :sum(t < 0.5 for t in taus)], muj[:, None], qj[:, sum(t < 0.5 for t in taus):]], dim=1).cpu().numpy()
    y = judge[3]
    for season, months in {"année": tuple(range(1, 13)), **SEASONS}.items():
        m = np.isin(judge[4], months)
        rank = (y[m, None] > qj[m]).sum(axis=1)  # 0 : sous q05 ; 7 : au-dessus de q95
        share = np.bincount(rank, minlength=8) / m.sum()
        report.append({"tete": "avec saison" if with_season else "sans saison", "saison": season, "jours": int(m.sum()), **{lab: round(100 * s, 1) for lab, s in zip(labels, share)}, "ecart_absolu_moyen": round(float(100 * np.abs(share - expected).mean()), 2), "dans_90": round(100 * float(((y[m] > qj[m, 0]) & (y[m] < qj[m, -1])).mean()), 1), "perte_quantiles": round(judge_loss, 4) if season == "année" else None})
    heads[with_season] = head
    torch.save({"state_dict": head.state_dict(), "static_mean": mean, "static_std": std, "taus": taus, "hidden": qc["hidden"], "season": with_season, "days_per_year": args.days_per_year}, out / f"tete-{args.mode}-{'saison' if with_season else 'sans-saison'}.pt")
table = pd.DataFrame(report)
print("Part des observations de la période de jugement dans chaque intervalle entre quantiles (attendu : " + ", ".join(f"{100 * e:g}" for e in expected) + " %), écart absolu moyen à l'attendu, part dans l'intervalle à 90 %, perte de quantiles")
print(table.to_string(index=False))
table.to_csv(out / f"jugement-{args.mode}.csv", index=False)

if args.apply:
    za = np.load(args.apply, allow_pickle=True)
    assert [str(s) for s in za["station_ids"]] == ids
    da = pd.DatetimeIndex(za["dates"])
    window = np.asarray((da >= args.start) & (da <= args.end))
    days = da[window]
    angle = 2 * np.pi * days.dayofyear.to_numpy() / args.days_per_year
    season = np.repeat(np.stack([np.sin(angle), np.cos(angle)], axis=1)[:, None, :], len(ids), axis=1).astype(np.float32)
    x = np.concatenate([np.repeat(x_st[None], window.sum(), axis=0), season], axis=2).reshape(-1, x_st.shape[1] + 2)
    mu = np.nan_to_num(za["q_sim"][window].astype(np.float64) / scale).astype(np.float32).reshape(1, -1)
    with torch.no_grad():
        offsets = heads[True](torch.tensor(x, device=device), torch.tensor(mu, device=device))[0].cpu().numpy().reshape(window.sum(), len(ids), len(taus)) * scale[None, :, None]
    target = out / f"stations-quantiles-{args.mode}-{args.start[:4]}-{args.end[:4]}.npz"
    np.savez_compressed(target, dates=za["dates"][window], station_ids=np.array(ids), q_sim=za["q_sim"][window], q_obs=za["q_obs"][window], q_quantiles=offsets.astype(np.float32), taus=np.array(taus))
    print(f"{target} : {window.sum()} jours, {len(ids)} stations, tête avec saison")
