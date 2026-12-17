"""Ensemble de forçages du modèle de graphe : la précipitation de CaSR est multipliée par un champ d'erreur lognormal corrélé dans le temps et dans l'espace, et le modèle entraîné est rejoué sans réentraînement aux stations.

Erreur multiplicative : P' = P exp(sigma e - sigma²/2), de moyenne 1. Le champ e est gaussien, de variance unité, corrélé dans l'espace par un noyau gaussien de longueur L (caractéristiques de Fourier aléatoires sur la position du tronçon en km) et dans le temps par un processus autorégressif d'ordre un de constante de temps tau jours. Les mêmes fréquences servent à tous les membres et à tous les lots, si bien que le champ d'un membre est continu d'un arbre d'exutoire à l'autre. La perturbation entre partout où la précipitation entre : la cellule, l'eau libre et les entrées normalisées de la GRU, mise en régime comprise.

Seuls les arbres d'exutoire qui portent une station sont simulés. Écrit `ensemble.npz` : dates, station_ids, q_members (configurations, membres, jours, stations) en m³/s, et la table des configurations (sigma, tau, longueur).

Les réglages de l'erreur et de l'ensemble sont dans la section `[ensemble]` d'une recette TOML (`ensemble-grid.toml`).

Usage : forcing_ensemble.py config modele.pt ensemble.toml out_dir --data-root Q --aux-root A
"""
import argparse
import itertools
import math
import sys
import time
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
    ap.add_argument("model")
    ap.add_argument("recipe")
    ap.add_argument("out")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--aux-root", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    ec = tomllib.loads(Path(args.recipe).read_text(encoding="utf-8"))["ensemble"]
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.aux_root:
        r_ = Path(args.aux_root)
        cfg["data"].update(auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = Path(cfg["data"]["recession_targets"])
    b_med = float(pl.read_csv(targets if targets.is_absolute() else tg.REPO.parents[1] / "meandre" / targets)["b"].median())
    cfg["_groundwater_exponent"] = 1.0 / (2.0 - b_med)
    D = tg.load(cfg, "all", whole=True)
    root = Path(cfg["data"]["root"])
    import json
    D["static_raw"] = np.load(root / "static.npy")
    D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
    p = cfg["period"]
    i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
    i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
    end = D["end"]
    g, st = D["g"], D["st"]
    up = np.unique(np.concatenate([n_ for _, n_ in tg.independent_groups(tg.upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0]))]))
    raw = np.concatenate([np.asarray(D["forcing"][i_train:i_train_end:7])[:, up], np.asarray(D["etp"][i_train:i_train_end:7])[:, up, None]], -1)
    norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
    del raw
    dev = torch.device(args.device)
    model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.eval()
    i_p = D["forcing_names"].index("P")

    # Position des tronçons en km, projection isotrope autour du centre du domaine, comme le champ spatial.
    lat0 = float(np.mean(g["lat"]))
    xy = np.stack([(g["lon"] - float(np.mean(g["lon"]))) * math.cos(math.radians(lat0)) * cfg["data"]["km_per_degree"], (g["lat"] - lat0) * cfg["data"]["km_per_degree"]], 1)
    rng = np.random.default_rng(ec["seed"])
    base_freq = rng.standard_normal((2, ec["features"]))
    phase = rng.uniform(0.0, 2.0 * np.pi, ec["features"])
    combos = list(itertools.product(ec["sigma"], ec["tau_days"], ec["length_km"]))
    T = end
    # Coefficients autorégressifs (configuration, membre, jour, caractéristique) ; les mêmes tirages d'innovation pour toutes les configurations, seule la mémoire change.
    shocks = rng.standard_normal((ec["members"], T, ec["features"])).astype(np.float32)
    coeffs = {}
    for c, (sigma, tau, length) in enumerate(combos):
        rho = math.exp(-1.0 / tau)
        a = np.empty_like(shocks)
        a[:, 0] = shocks[:, 0]
        for t in range(1, T):
            a[:, t] = rho * a[:, t - 1] + math.sqrt(1.0 - rho * rho) * shocks[:, t]
        coeffs[c] = a
    n_out = end - i_train
    q_members = np.full((len(combos), ec["members"], n_out, len(D["ids"])), np.nan, np.float32)
    # Lots des seuls arbres d'exutoire qui portent une station, remplis jusqu'au nombre de tronçons de l'entraînement.
    batches, cur, size = [], [], 0
    for gi in sorted((gi for gi, (s_, _) in enumerate(D["groups"]) if s_), key=lambda gi: -D["groups"][gi][1].size):
        n_ = D["groups"][gi][1].size
        if cur and size + n_ > cfg["training"]["max_batch_nodes"]:
            batches.append(cur)
            cur, size = [], 0
        cur.append(gi)
        size += n_
    batches = (batches + [cur])[:ec["max_batches"] or None]
    tg.log(f"{len(batches)} lots portant des stations, {len(combos)} configurations, {ec['members']} membres")
    for k, group_ids in enumerate(batches):
        t0 = time.time()
        b = tg.Batch(cfg, D, group_ids, dev, norm)
        precip0 = b.precip.clone()
        p_in0 = b.inputs[..., i_p].clone()
        for c, (sigma, tau, length) in enumerate(combos):
            phi = torch.tensor(math.sqrt(2.0 / ec["features"]) * np.cos(xy[b.global_nodes] @ (base_freq / length) + phase), dtype=torch.float32, device=dev)
            for m in range(ec["members"]):
                field = torch.tensor(coeffs[c][m], device=dev) @ phi.T  # (jours, tronçons), variance proche de un
                factor = torch.exp(sigma * field - 0.5 * sigma * sigma)
                b.precip = precip0 * factor
                b.inputs[..., i_p] = (b.precip - float(norm[0][i_p])) / float(norm[1][i_p])
                with torch.no_grad():
                    state = tg.spinup(model, b, i_train, p.get("prediction_spinup_passes", p["spinup_passes"]))
                    q_b, _, _, _ = tg.simulate(model, b, i_train, end, state=state, grad=False)
                q_members[c, m][:, b.stations] = q_b.float().cpu().numpy()
        b.precip, b.inputs[..., i_p] = precip0, p_in0
        tg.log(f"lot {k + 1}/{len(batches)} : {b.n} tronçons, {b.stations.size} stations, {time.time() - t0:.0f} s")
        del b
    np.savez_compressed(out / "ensemble.npz", dates=D["dates"][i_train:end], station_ids=np.array(D["ids"]), q_members=q_members, sigma=np.array([c_[0] for c_ in combos]), tau_days=np.array([c_[1] for c_ in combos]), length_km=np.array([c_[2] for c_ in combos]))
    tg.log(f"ensemble écrit dans {out} : {len(combos)} configurations, {ec['members']} membres, {n_out} jours")


if __name__ == "__main__":
    main()
