"""Barreau 3 de l'échelle d'épreuves de la colonne à lois apprises (2026-12-07) : la colonne seule, un bassin jaugé = un tronçon, hors pilote.

Question : la structure à trois stocks atteint-elle la perte reconditionnée sur les bassins d'un territoire, à quel niveau par rapport au modèle à six tranches et au modèle du 21 novembre passés sans entraînement sur les mêmes stations ?

Entrées : le fichier de la sonde des entrées de la colonne (probe.column_inputs, meandre/probes/column_inputs.py), qui porte par tronçon l'apport au sol (pluie et fonte de la neige clonée, sans interception), l'ETP de Penman sans K_c, la température et les attributs du territoire, avec les poids de bassin de chaque station ; le banc en fait des moyennes de bassin. Le vecteur de chaque bassin sort d'un petit réseau sur ses attributs. Le routage est un noyau de dix jours appris, positif et de somme 1, qui conserve le volume.

Entraînement : gradient sur la série entière 2001-2018, sans coupure en blocs ; la perte d'entraînement est celle du pilote (mêmes fonctions, poids 1 à chaque terme), sur 2003-2018 après deux ans de mise en régime. Jugement : perte de validation du pilote, 2019-2021, station par station.

Épreuve spatiale (pli k sur n) : les stations sont regroupées en bassins indépendants (deux bassins qui partagent un tronçon sont dans le même groupe), les groupes répartis en n plis de tailles voisines ; les stations du pli k sont retirées de la perte d'entraînement et jugées comme bassins jamais vus, sans territoire commun avec un bassin d'entraînement. Une première version répartissait les stations une à une : 28 des 37 bassins du SLSO partageaient alors des tronçons avec un bassin d'entraînement (2026-12-07).

Limites : les prélèvements et rejets ne sont pas retirés ; un bassin emboîté est traité comme indépendant.

Usage : python fit_basins.py <entrees-territoire.npz> <dossier de sortie> [itérations] [pli k] [nombre de plis n]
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


def main(inputs_path, out_dir, iterations=300, fold=None, n_folds=None):
    torch.set_num_threads(1)  # tableaux minuscules : un fil est plus rapide que quatre (mesuré le 2026-12-07)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    territory = Path(inputs_path).stem.split("-")[-1]
    D = np.load(inputs_path, allow_pickle=True)
    dates = pd.DatetimeIndex(D["dates"])
    ids = [s if ":" in str(s) else f"{territory}:{s}" for s in map(str, D["station_ids"])]
    W = torch.tensor(D["basin_weights"])  # (stations, tronçons)
    node_area = torch.tensor(D["area_km2"])
    area = ((W > 0).float() * node_area[None, :]).sum(1)
    to_m3s = area * 1000.0 / 86400.0
    apport = torch.tensor(D["apport"]) @ W.T
    etp = (torch.tensor(D["etp"]) @ W.T).clamp(min=0.0)
    temp = torch.tensor(D["tmean"]) @ W.T
    attr = W @ torch.tensor(D["attributes"])
    attr = torch.cat([attr, torch.log(area)[:, None]], dim=1)
    attr = (attr - attr.mean(0)) / attr.std(0).clamp(min=1e-6)
    q_obs = torch.tensor(D["q_obs"])
    assert q_obs.shape[0] == len(dates), "débits observés non alignés sur les dates du forçage"
    doy = torch.tensor(dates.dayofyear.to_numpy())
    train = np.flatnonzero((dates >= "2001-01-01") & (dates <= "2018-12-31"))
    scored = np.asarray(dates[train] >= "2003-01-01")
    val = np.asarray((dates >= "2019-01-01") & (dates <= "2021-12-31"))
    thresholds = []
    for s in range(len(ids)):
        q = D["q_obs"][train, s]
        q = q[np.isfinite(q)]
        thresholds.append(float(np.quantile(q, 0.75)) if len(q) > 100 else float("inf"))
    thresholds = torch.tensor(thresholds)
    keep = torch.isfinite(thresholds)
    held_out = torch.zeros(len(ids), dtype=torch.bool)
    if fold is not None:
        # Plis par GROUPES de bassins indépendants : deux bassins qui partagent un tronçon (emboîtés) sont toujours dans le même pli, pour qu'un bassin écarté ne partage aucun territoire avec un bassin d'entraînement.
        share = (W > 0).float() @ (W > 0).float().T > 0
        group = list(range(len(ids)))
        def root(i):
            while group[i] != i:
                i = group[i]
            return i
        for i in range(len(ids)):
            for j in range(len(ids)):
                if share[i, j]:
                    group[root(i)] = root(j)
        roots = sorted({root(i) for i in range(len(ids))})
        sizes = {r: sum(root(i) == r for i in range(len(ids))) for r in roots}
        load = [0] * n_folds
        assigned = {}
        for r in sorted(np.random.default_rng(2026).permutation(roots).tolist(), key=lambda r: -sizes[r]):
            k = int(np.argmin(load))
            assigned[r] = k
            load[k] += sizes[r]
        held_out = torch.tensor([assigned[root(i)] == fold for i in range(len(ids))])
        print(f"{len(roots)} groupes de bassins indépendants, plis de {load} stations", flush=True)
        print(f"pli {fold} sur {n_folds} : {int((held_out & keep).sum())} stations écartées de l'entraînement : " + ", ".join(i for i, h in zip(ids, held_out.tolist()) if h), flush=True)
    fit = keep & ~held_out
    print(f"{len(ids)} stations, {int(keep.sum())} avec assez de débits 2001-2018 ; jours {len(dates)} ; aire médiane {float(area.median()):.0f} km2 ; apport moyen {float(apport.mean()) * 365.25:.0f} mm/an, ETP {float(etp.mean()) * 365.25:.0f} mm/an", flush=True)
    torch.manual_seed(7)
    model = BasinModel(attr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    t_tr = torch.tensor(train)
    log = []
    for it in range(iterations + 1):
        t0 = time.time()
        routed, _, _ = model(attr, apport[t_tr], etp[t_tr], temp[t_tr])
        q_sim = routed * to_m3s
        loss = training_loss(q_obs[t_tr][scored][:, fit], q_sim[scored][:, fit], doy[t_tr][scored], thresholds[fit])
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
            if fold is not None:
                line["perte_validation_ecartees"] = float(tab[ok & held_out.numpy()].sum(1).mean())
                tab["ecartee"] = held_out.numpy()
            tab.to_csv(out_dir / f"validation-{territory}-it{it:04d}.csv")
            np.savez_compressed(out_dir / f"series-{territory}-it{it:04d}.npz", q_sim=q_all.numpy(), q_obs=D["q_obs"], dates=D["dates"], station_ids=np.array(ids, dtype=object), **{k: v.numpy() for k, v in out_all.items()})
        log.append(line)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()), flush=True)
    pd.DataFrame(log).to_csv(out_dir / f"journal-{territory}.csv", index=False)
    torch.save(model.state_dict(), out_dir / f"modele-{territory}.pt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300, int(sys.argv[4]) if len(sys.argv) > 4 else None, int(sys.argv[5]) if len(sys.argv) > 5 else None)
