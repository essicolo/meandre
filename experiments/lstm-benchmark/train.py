"""Réseau récurrent témoin (LSTM ou GRU), régional, sur le jeu de `build_dataset.py` : un seul réseau pour toutes les stations, entrées journalières et attributs statiques.

Configuration de Kratzert et al. (2019) : séquences de 365 jours, 256 unités, abandon de 0,4 avant la sortie, perte NSE* (écart quadratique pondéré par l'écart-type du débit de chaque station). Débit cible : débit de la station rapporté à sa moyenne d'entraînement. La sortie prédit les 30 derniers jours de chaque séquence. Périodes de meandre : entraînement 2001-2018 (2000 sert de mise en route des séquences), sélection 2019-2021, évaluation 2022-2024 ; le nombre d'époques est fixé d'avance et la sélection n'est qu'imprimée.

Usage : python train.py <dataset.npz> <sortie.npz> <graine> [--cellule lstm|gru] [--sans-reconstitues] [--epoques 30]
--unites fixe la taille de l'état caché (256 par défaut) ; --sans-attributs met les attributs statiques à zéro.
--pli k/n retire de l'entraînement les stations du pli k (de 1 à n ; partage aléatoire fixe, graine 0). La cible est alors le débit spécifique en mm/j (débit / aire de drainage), qui ne demande aucune observation à la station : le débit simulé des stations du pli est celui d'un bassin jamais vu. La sortie porte le masque `held_out`.
--cellule gru remplace la cellule LSTM par une GRU (Cho et al. 2014), à configuration égale ; pas de biais de porte d'oubli, que la GRU n'a pas.
--sans-reconstitues retire de la perte les débits que le CEHQ a reconstitués (remarques R ou E).
La sortie a le format des passes de meandre (dates, station_ids, q_sim, q_obs) sur 2001-2024.
"""
import argparse
import time

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
parser.add_argument("output")
parser.add_argument("seed", type=int)
parser.add_argument("--sans-reconstitues", dest="measured_only", action="store_true")
parser.add_argument("--epoques", dest="epochs", type=int, default=30)
parser.add_argument("--cellule", dest="cell", choices=["lstm", "gru"], default="lstm")
parser.add_argument("--unites", dest="hidden", type=int, default=256)
parser.add_argument("--sans-attributs", dest="no_static", action="store_true")
parser.add_argument("--pli", dest="fold", type=str, default=None)
parser.add_argument("--echantillons", dest="samples", type=int, default=200_000)
args = parser.parse_args()

SEQ, LAST, HIDDEN, BATCH = 365, 30, args.hidden, 256
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
z = np.load(args.dataset, allow_pickle=True)
dates = np.array(z["dates"])
forcing = z["forcing"].astype(np.float32)
static = z["static"].astype(np.float32)
observed = z["observed"].astype(np.float32)
reconstructed = z["reconstructed"]
n_days, n_stations, _ = forcing.shape
train = (dates >= "2001-01-01") & (dates <= "2018-12-31")
valid = (dates >= "2019-01-01") & (dates <= "2021-12-31")

# Normalisation : statistiques de la seule période d'entraînement.
f_mean, f_std = forcing[train].reshape(-1, forcing.shape[2]).mean(0), forcing[train].reshape(-1, forcing.shape[2]).std(0)
s_mean, s_std = static.mean(0), static.std(0) + 1e-6
x_dyn = (forcing - f_mean) / f_std
x_sta = (static - s_mean) / s_std
if args.no_static:
    x_sta = np.zeros_like(x_sta)
held_out = np.zeros(observed.shape[1], dtype=bool)
if args.fold:
    k, n = (int(x) for x in args.fold.split("/"))
    held_out[np.random.default_rng(0).permutation(observed.shape[1])[k - 1::n]] = True
    # Débit spécifique : m³/s -> mm/j par l'aire de drainage, connue sans observation.
    q_mean = np.exp(z["static"][:, list(z["static_names"]).index("log_area_km2")]).astype(np.float32) / 86.4
else:
    q_mean = np.nanmean(np.where(train[:, None], observed, np.nan), axis=0)
target = observed / q_mean
target_std = np.nanstd(np.where(train[:, None], target, np.nan), axis=0)
if args.fold:
    target_std = np.where(np.isfinite(target_std), target_std, np.nanmedian(target_std))
usable = np.isfinite(target)
if args.measured_only:
    usable &= reconstructed != 1
x_all = torch.tensor(np.concatenate([x_dyn, np.broadcast_to(x_sta, (n_days,) + x_sta.shape)], axis=2), device=device)
y_all = torch.tensor(np.nan_to_num(target), device=device)
m_all = torch.tensor(usable, device=device)
w_station = torch.tensor(1.0 / (target_std + 0.1) ** 2, device=device, dtype=torch.float32)

# Fins de séquence admissibles : dans l'entraînement, au moins un débit utilisable parmi les 30 derniers jours.
ends = np.flatnonzero(train)
ends = ends[ends >= SEQ - 1]
candidates = [(e, s) for s in range(n_stations) if not held_out[s] for e in ends if usable[e - LAST + 1:e + 1, s].any()]
candidates = np.array(candidates)
print(f"{len(candidates)} séquences d'entraînement admissibles ; {'débits mesurés seulement' if args.measured_only else 'tous les débits observés'} ; graine {args.seed} ; cellule {args.cell} ; {device}")


class Model(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.rnn = (torch.nn.LSTM if args.cell == "lstm" else torch.nn.GRU)(n_in, HIDDEN, batch_first=True)
        self.drop = torch.nn.Dropout(0.4)
        self.head = torch.nn.Linear(HIDDEN, 1)
        # Biais de la porte d'oubli à 3, comme Kratzert : la mémoire longue est disponible dès le départ (LSTM seulement).
        if args.cell == "lstm":
            with torch.no_grad():
                self.rnn.bias_hh_l0[HIDDEN:2 * HIDDEN] = 3.0

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(self.drop(h[:, -LAST:])).squeeze(-1)


model = Model(x_all.shape[2]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
offsets = torch.arange(-SEQ + 1, 1, device=device)


def batch_inputs(end_days, stations):
    idx = end_days[:, None] + offsets[None, :]
    return x_all[idx, stations[:, None]]


def simulate(days):
    """Débit simulé (m³/s) aux jours demandés, par séquences de 365 jours finissant chaque jour."""
    model.eval()
    out = np.full((len(days), n_stations), np.nan, dtype=np.float32)
    with torch.no_grad():
        for s in range(n_stations):
            for k in range(0, len(days), 2048):
                e = torch.tensor(days[k:k + 2048], device=device)
                x = batch_inputs(e, torch.full_like(e, s))
                h, _ = model.rnn(x)
                out[k:k + 2048, s] = (model.head(h[:, -1]).squeeze(-1).cpu().numpy()) * q_mean[s]
    model.train()
    return out


def nse_median(sim, obs):
    vals = []
    for s in range(obs.shape[1]):
        ok = np.isfinite(obs[:, s]) & np.isfinite(sim[:, s])
        if ok.sum() >= 300:
            o = obs[ok, s]
            vals.append(1.0 - ((sim[ok, s] - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())
    return float(np.median(vals))


valid_days = np.flatnonzero(valid)
for epoch in range(1, args.epochs + 1):
    lr = 1e-3 if epoch <= 10 else (5e-4 if epoch <= 20 else 1e-4)
    for g in opt.param_groups:
        g["lr"] = lr
    pick = candidates[rng.choice(len(candidates), size=min(args.samples, len(candidates)), replace=False)]
    t0, total = time.time(), 0.0
    for k in range(0, len(pick), BATCH):
        e = torch.tensor(pick[k:k + BATCH, 0], device=device)
        s = torch.tensor(pick[k:k + BATCH, 1], device=device)
        pred = model(batch_inputs(e, s))
        tgt_idx = e[:, None] + torch.arange(-LAST + 1, 1, device=device)[None, :]
        y, m = y_all[tgt_idx, s[:, None]], m_all[tgt_idx, s[:, None]]
        err = (pred - y) ** 2 * w_station[s][:, None]
        loss = (err * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.detach().item() * len(e)
    sim_valid = simulate(valid_days)
    print(f"époque {epoch} : perte {total / len(pick):.4f} ; NSE médian 2019-2021 {nse_median(sim_valid, observed[valid_days]):.3f} ; {time.time() - t0:.0f} s", flush=True)

days = np.flatnonzero((dates >= "2001-01-01") & (dates <= "2024-12-31"))
q_sim = simulate(days)
np.savez_compressed(args.output, dates=dates[days], station_ids=z["station_ids"], q_sim=q_sim, q_obs=observed[days], seed=args.seed, measured_only=args.measured_only, cell=args.cell, held_out=held_out)
ev = (dates[days] >= "2022-01-01")
print(f"NSE médian 2022-2024 : {nse_median(q_sim[ev], observed[days][ev]):.3f} ; sortie {args.output}")
