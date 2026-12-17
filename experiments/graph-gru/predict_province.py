"""Passe provinciale d'un modèle de graphe entraîné : débit journalier de tous les tronçons du domaine, jaugés ou non, de 2001 à la fin du forçage.

Chaque arbre d'exutoire est simulé en entier, avec la même mise en régime qu'à l'entraînement. La normalisation des entrées est recalculée comme à l'entraînement, sur les tronçons en amont des stations et la période d'entraînement. Avec `--no-withdrawals`, prélèvements et rejets sont retirés : l'écart entre les deux passes est la réponse du modèle aux usages de l'eau.

    python experiments/graph-gru/predict_province.py experiments/graph-gru/config.toml D:/meandre-data/graph-gru/runs/tout/modele-e20.pt D:/meandre-data/graph-gru/province/tout-e20

Écrit `q.npy` (T, N) en m³/s, float32, dans l'ordre des tronçons de `graph.npz`, `dates.npy`, `flux.npz` (moyennes par tronçon des flux de la cellule en mm/j sur la période simulée) et `stations.csv` (débit simulé aux stations, pour comparaison aux séries de validation).
"""
import argparse
import json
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
    ap.add_argument("out")
    ap.add_argument("--data-root", default="")  # jeu complet d'extract_domain.py ; par défaut [data] root
    ap.add_argument("--aux-root", default="")  # dossier d'export_upstream.py dont lire les tables auxiliaires
    ap.add_argument("--no-withdrawals", action="store_true")
    ap.add_argument("--max-batch-nodes", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-batches", type=int, default=None)  # test de coût : arrêt après ce nombre de lots
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    ap_aux = args.aux_root
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if ap_aux:  # jeu réduit copié sur une autre machine : tables auxiliaires, cibles de récession et plis sous ce dossier
        r_ = Path(ap_aux)
        cfg["data"].update(auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = Path(cfg["data"]["recession_targets"])
    b_med = float(pl.read_csv(targets if targets.is_absolute() else tg.REPO.parents[1] / "meandre" / targets)["b"].median())
    cfg["_groundwater_exponent"] = 1.0 / (2.0 - b_med)
    D = tg.load(cfg, "all", whole=True)
    root = Path(cfg["data"]["root"])
    D["static_raw"] = np.load(root / "static.npy")
    D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
    if args.no_withdrawals:
        D["withdrawals"] = {k: (np.zeros_like(v) if k.endswith(("_m3s", "_mm_per_day")) else v) for k, v in D["withdrawals"].items()}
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
    n_all = g["topo_order"].shape[0]
    q = np.lib.format.open_memmap(out / "q.npy", mode="w+", dtype=np.float32, shape=(end - i_train, n_all))
    flux_sum = np.zeros((5, n_all), np.float64)
    q_st = np.full((end - i_train, len(D["ids"])), np.nan, np.float32)
    max_nodes = args.max_batch_nodes or cfg["training"]["max_batch_nodes"]
    batches = tg.make_batches(D, max_nodes, np.random.default_rng(0))[:args.max_batches]
    for k, group_ids in enumerate(batches):
        t0 = time.time()
        b = tg.Batch(cfg, D, group_ids, dev, norm)
        with torch.no_grad():
            state = tg.spinup(model, b, i_train, p.get("prediction_spinup_passes", p["spinup_passes"]))
            q_b, _, _, flux = tg.simulate(model, b, i_train, end, state=state, grad=False, all_nodes=True)
        q_b = q_b.float().cpu().numpy()
        q[:, b.global_nodes] = q_b
        flux_sum[:, b.global_nodes] = flux.double().cpu().numpy()
        pos = -np.ones(n_all, np.int64)
        pos[b.global_nodes] = np.arange(b.n)
        if b.stations.size:
            q_st[:, b.stations] = q_b[:, pos[st["station_idx"][b.stations]]]
        tg.log(f"lot {k + 1}/{len(batches)} : {b.n} tronçons, {b.stations.size} stations, {time.time() - t0:.0f} s")
        del b
    q.flush()
    np.save(out / "dates.npy", D["dates"][i_train:end])
    np.savez(out / "flux.npz", **{k: flux_sum[i].astype(np.float32) for i, k in enumerate(("q_fast", "q_interflow", "q_base", "etr", "pumping_taken"))})
    pl.DataFrame({"date": D["dates"][i_train:end], **{s: q_st[:, i] for i, s in enumerate(D["ids"])}}).write_csv(out / "stations.csv")
    tg.log(f"passe provinciale écrite dans {out} : {end - i_train} jours, {n_all} tronçons, prélèvements {'retirés' if args.no_withdrawals else 'inclus'}")


if __name__ == "__main__":
    main()
