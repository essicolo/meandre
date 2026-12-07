"""Barreau 3 de l'échelle d'épreuves de la colonne à lois apprises (2026-12-07) : la colonne seule, un bassin jaugé = un tronçon, hors pilote.

Question : la structure à trois stocks atteint-elle la perte reconditionnée sur les bassins d'un territoire, à quel niveau par rapport au modèle à six tranches et au modèle du 21 novembre passés sans entraînement sur les mêmes stations ?

Entrées, tirées d'une passe du pilote (ETL_DUMP_STATIONS et ETL_DUMP_Q) : apport au sol (pluie et fonte de la neige clonée), ETP de Penman, températures et attributs du territoire, moyennés sur le bassin de chaque station. Le vecteur de chaque bassin sort d'un petit réseau sur ses attributs. Le routage est un noyau de dix jours appris, positif et de somme 1, qui conserve le volume.

Entraînement : gradient sur la série entière 2001-2018, sans coupure en blocs ; la perte d'entraînement est celle du pilote (mêmes fonctions, poids 1 à chaque terme), sur 2003-2018 après deux ans de mise en régime. Jugement : perte de validation du pilote, 2019-2021, station par station.

Limites : les prélèvements et rejets ne sont pas retirés ; un bassin emboîté est traité comme indépendant ; l'épreuve est temporelle, pas spatiale.

Usage : python fit_basins.py <stations.npz> <q.npz> <dossier de sortie> [itérations]
"""
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meandre.training.loss import differentiable_beta_loss, differentiable_dq_loss, differentiable_fdc_low_loss, differentiable_gamma_loss, differentiable_peak_ratio_loss, differentiable_r_loss, differentiable_summer_min_loss
from meandre.training.trainer import Trainer
from meandre.vertical.learned_column import LearnedColumn, LearnedColumnConfig

TERMS = {"synchronisme": "w_r", "volume": "w_beta", "variabilite": "w_gamma", "pointes": "w_peak_ratio", "etiage_ete": "w_summer_min", "soutien": "w_fdc_low", "variations": "w_dq"}
KERNEL_DAYS = 10
CONFIG = LearnedColumnConfig(n_columns=4, latent_dim=8, hidden=32, n_monotone=4, capacity_mm=(100.0, 100.0, 300.0), forcing_scale_mm=10.0, temperature_scale_c=10.0)


class BasinModel(nn.Module):
    def __init__(self, n_attributes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_attributes, 32), nn.SiLU(), nn.Linear(32, CONFIG.latent_dim))
        self.column = LearnedColumn(CONFIG)
        self.kernel_head = nn.Linear(CONFIG.latent_dim, KERNEL_DAYS)

    def forward(self, attributes, apport, etp, temp, state=None):
        latent = self.encoder(attributes)
        state = self.column.initial_state(apport.shape[1]) if state is None else state
        out, state = self.column.run(state, apport, etp, temp, latent, torch.zeros_like(apport))
        runoff = out["q_fast"] + out["q_interflow"] + out["q_base"]  # mm/j, (T, S)
        kernel = torch.softmax(self.kernel_head(latent), dim=-1)  # (S, K)
        padded = torch.cat([runoff.new_zeros(KERNEL_DAYS - 1, runoff.shape[1]), runoff])
        routed = sum(kernel[:, k] * padded[KERNEL_DAYS - 1 - k:KERNEL_DAYS - 1 - k + runoff.shape[0]] for k in range(KERNEL_DAYS))
        return routed, out, state


def training_loss(q_obs, q_sim, doy, thresholds):
    summer = differentiable_summer_min_loss(q_obs, q_sim, doy)
    per_station = []
    for s in range(q_sim.shape[1]):
        v = ~torch.isnan(q_obs[:, s])
        if int(v.sum()) < 365:
            continue
        qo, qs = q_obs[v, s], q_sim[v, s]
        t = differentiable_r_loss(qo, qs) + differentiable_beta_loss(qo, qs) + differentiable_gamma_loss(qo, qs) + differentiable_dq_loss(qo, qs) + differentiable_fdc_low_loss(qo, qs) + differentiable_peak_ratio_loss(qo, qs, thresholds[s]) + summer[s]
        per_station.append(t)
    return torch.stack(per_station).mean()


def validation_table(q_obs, q_sim, doy, thresholds, ids):
    rows = {}
    for s, sid in enumerate(ids):
        row = {}
        for name, wk in TERMS.items():
            tr = Trainer.__new__(Trainer)
            tr.loss_fn = types.SimpleNamespace(w_kge=0.0, w_pbias=0.0, w_log_mse=0.0, w_low_flow=0.0, w_mse=0.0, **{w: 0.0 for w in TERMS.values()}, peak_threshold=thresholds[s:s + 1])
            setattr(tr.loss_fn, wk, 1.0)
            row[name] = tr._validation_discharge_loss(q_obs[:, s:s + 1], q_sim[:, s:s + 1], doy)
        rows[sid] = row
    return pd.DataFrame(rows).T


def main(stations_path, q_path, out_dir, iterations=300):
    torch.set_num_threads(1)  # tableaux minuscules : un fil est plus rapide que quatre (mesuré le 2026-12-07)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    territory = Path(stations_path).stem.split("-")[1]
    D = np.load(stations_path, allow_pickle=True)
    Q = np.load(q_path, allow_pickle=True)
    dates = pd.DatetimeIndex(D["dates"])
    assert list(Q["dates"]) == list(D["dates"]), "périodes différentes entre les deux fichiers"
    ids = [s if ":" in str(s) else f"{territory}:{s}" for s in map(str, D["station_ids"])]
    area = torch.tensor(D["basin_area_km2"], dtype=torch.float32)
    to_m3s = area * 1000.0 / 86400.0
    apport = torch.tensor(D["basin_snowmelt"], dtype=torch.float32)
    etp = torch.tensor(D["basin_etp"], dtype=torch.float32).clamp(min=0.0)
    forcing = torch.tensor(D["basin_forcing"], dtype=torch.float32)
    temp = 0.5 * (forcing[..., 1] + forcing[..., 2])
    attr = torch.tensor(D["basin_attributes"], dtype=torch.float32)
    attr = torch.cat([attr, torch.log(area)[:, None]], dim=1)
    attr = (attr - attr.mean(0)) / attr.std(0).clamp(min=1e-6)
    q_obs = torch.tensor(Q["q_obs"], dtype=torch.float32)
    doy = torch.tensor(dates.dayofyear.to_numpy())
    train = np.flatnonzero((dates >= "2001-01-01") & (dates <= "2018-12-31"))
    scored = (dates[train] >= "2003-01-01").to_numpy() if hasattr(dates[train] >= "2003-01-01", "to_numpy") else np.asarray(dates[train] >= "2003-01-01")
    val = (dates >= "2019-01-01") & (dates <= "2021-12-31")
    thresholds = []
    for s in range(len(ids)):
        q = Q["q_obs"][train, s]
        q = q[np.isfinite(q)]
        thresholds.append(float(np.quantile(q, 0.75)) if len(q) > 100 else float("inf"))
    thresholds = torch.tensor(thresholds)
    keep = torch.isfinite(thresholds)
    print(f"{len(ids)} stations, {int(keep.sum())} avec assez de débits 2001-2018 ; jours {len(dates)} ; aire médiane {float(area.median()):.0f} km2", flush=True)
    torch.manual_seed(7)
    model = BasinModel(attr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    t_tr = torch.tensor(train)
    log = []
    for it in range(iterations + 1):
        t0 = time.time()
        routed, _, _ = model(attr, apport[t_tr], etp[t_tr], temp[t_tr])
        q_sim = routed * to_m3s
        loss = training_loss(q_obs[t_tr][scored][:, keep], q_sim[scored][:, keep], doy[t_tr][scored], thresholds[keep])
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        line = {"iteration": it, "perte_entrainement": float(loss), "norme_gradient": gnorm, "secondes": time.time() - t0}
        if it % 25 == 0:
            with torch.no_grad():
                routed_all, out_all, _ = model(attr, apport, etp, temp)
            q_all = routed_all * to_m3s
            tab = validation_table(q_obs[val], q_all[val], doy[val], thresholds, ids)
            ok = keep.numpy() & np.isfinite(tab.sum(1).to_numpy())
            line["perte_validation"] = float(tab[ok].sum(1).mean())
            tab.to_csv(out_dir / f"validation-{territory}-it{it:04d}.csv")
            np.savez_compressed(out_dir / f"series-{territory}-it{it:04d}.npz", q_sim=q_all.numpy(), dates=D["dates"], station_ids=np.array(ids, dtype=object), **{k: v.numpy() for k, v in out_all.items()})
        log.append(line)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()), flush=True)
    pd.DataFrame(log).to_csv(out_dir / f"journal-{territory}.csv", index=False)
    torch.save(model.state_dict(), out_dir / f"modele-{territory}.pt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 300)
