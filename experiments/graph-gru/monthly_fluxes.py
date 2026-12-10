"""Flux moyens de la cellule par mois de l'année, sur les bassins des stations écartées d'un pli, pour un modèle entraîné.

Passe sans gradient, même mise en régime et même découpage en lots qu'à la validation. Pour chaque mois de l'année, moyenne sur les jours de la période et sur la surface de terre des tronçons en amont des stations écartées : pluie, chute de neige, fonte, ETP, ET réelle, ruissellement, écoulement hypodermique, débit de la nappe, recharge, et stocks moyens. Le débit observé et simulé des stations écartées, en mm/j de leur bassin, est ajouté pour comparaison.

    python experiments/graph-gru/monthly_fluxes.py config.toml runs/pli-2-cellule/modele-e07.pt --fold 2 --out flux-mois.csv
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402

FLUX_KEYS = ("q_fast", "q_interflow", "q_base", "etr", "recharge", "melt", "snowfall")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("--fold", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        r_ = Path(args.data_root)
        cfg["data"].update(root=str(r_), auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    targets = Path(cfg["data"]["recession_targets"])
    b_med = float(pl.read_csv(targets if targets.is_absolute() else tg.REPO.parents[1] / "meandre" / targets)["b"].median())
    cfg["_groundwater_exponent"] = 1.0 / (2.0 - b_med)
    D = tg.load(cfg, args.fold)
    root = Path(cfg["data"]["root"])
    D["static_raw"] = np.load(root / "static.npy")
    D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
    p = cfg["period"]
    i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
    i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
    end = D["end"]
    raw = np.concatenate([D["forcing"][i_train:i_train_end:7], D["etp"][i_train:i_train_end:7, :, None]], -1)
    norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
    del raw
    g, st = D["g"], D["st"]
    held_idx = np.flatnonzero(D["held"])
    sets = tg.upstream_sets(g["edge_index"], st["station_idx"][held_idx], g["topo_order"].shape[0])
    held_nodes = np.unique(np.concatenate([np.fromiter(s, np.int64) for s in sets]))
    months = D["days"][i_train:end].month.to_numpy() - 1
    month_days = np.bincount(months, minlength=12).astype(np.float64)
    names = ("precip", "etp") + FLUX_KEYS + ("snow", "root", "hill", "ground")
    acc = np.zeros((len(names), 12))
    weight_total = 0.0
    dev = torch.device(args.device)
    model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    loaded = model.load_state_dict(torch.load(args.model, map_location=dev), strict=False)
    assert not loaded.unexpected_keys, f"poids du point de reprise absents du modèle décrit par la configuration : {loaded.unexpected_keys}"
    model.eval()
    spin_days = i_train
    month_t = torch.tensor(months, device=dev)
    for group_ids in tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0)):
        b = tg.Batch(cfg, D, group_ids, dev, norm)
        sel = np.isin(b.global_nodes, held_nodes)
        if not sel.any():
            del b
            continue
        w = (b.area_km2 * (1.0 - b.f_water)).double()
        w = torch.where(torch.tensor(sel, device=dev), w, torch.zeros_like(w))
        weight_total += float(w.sum())
        with torch.no_grad():
            state = tg.spinup(model, b, spin_days, p.get("prediction_spinup_passes", p["spinup_passes"]))
            stores = state[0]
            laws = model.cell.static_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
            gates = None if model.cell.config.gru_reads_stores else model.cell.gate_terms(b.inputs[:end], laws.latent)
            chunk = model.cell.config.gate_chunk_days
            for lo in range(i_train, end, chunk):
                hi = min(lo + chunk, end)
                out, stores = model.cell.run(stores, b.precip[lo:hi], b.temp[lo:hi], b.etp[lo:hi], None if gates is None else gates[lo:hi], laws, b.pumping[lo:hi], keep_states=True, forcing=b.inputs[lo:hi])
                series = [b.precip[lo:hi], b.etp[lo:hi]] + [out[k] for k in FLUX_KEYS] + [out["storage"][..., i] for i in range(4)]
                m = month_t[lo - i_train:hi - i_train]
                for i, s in enumerate(series):
                    per_day = (s.double() * w).sum(-1)
                    acc[i] += torch.zeros(12, dtype=torch.float64, device=dev).index_add_(0, m, per_day).cpu().numpy()
        del b
    acc /= weight_total * month_days
    tab = pl.DataFrame({"mois": np.arange(1, 13), **{n_: acc[i] for i, n_ in enumerate(names)}})
    q_obs = st["q_obs"][i_train:end][:, held_idx].astype(np.float64) / (g["area_km2_physical"][st["station_idx"][held_idx]] / 86.4)
    ok = np.isfinite(q_obs)
    tab = tab.with_columns(pl.Series("q_obs_mm", [float(np.nanmean(np.where(ok[months == k], q_obs[months == k], np.nan))) for k in range(12)]), (pl.col("q_fast") + pl.col("q_interflow") + pl.col("q_base")).alias("q_cellule"))
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=2):
        print(f"Flux de la cellule en mm/j, stocks en mm, moyenne {str(D['dates'][i_train])[:10]} à {str(D['dates'][end - 1])[:10]} sur la terre des bassins des {held_idx.size} stations écartées du pli {args.fold}")
        print(tab)
    tab.write_csv(args.out)


if __name__ == "__main__":
    main()
