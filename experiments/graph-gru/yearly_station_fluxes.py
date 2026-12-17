"""Flux et stocks de la cellule par station, par année et par mois, pour un modèle entraîné : moyenne sur la surface de terre des tronçons en amont de chaque station.

Passe sans gradient, mise en régime des passes hors entraînement (`prediction_spinup_passes`), de `train_start` à `val_end` ; la période d'évaluation finale n'est pas simulée. Sert à situer, année par année, quel flux ou quel stock porte la réponse du débit d'été aux années sèches. Écrit un npz : `values` (grandeurs, mois, stations) en mm/j pour les flux et en mm pour les stocks, `names`, `months` (premier jour de chaque mois), `station_ids`.

    python experiments/graph-gru/yearly_station_fluxes.py config.toml modele-e16.pt sortie.npz --data-root R
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402

FLUX_KEYS = ("q_fast", "q_interflow", "q_base", "etr", "recharge", "pumping_taken", "melt", "snowfall")
STORE_NAMES = ("snow", "root", "hill", "ground")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("out")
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
    D = tg.load(cfg, "all")
    root = Path(cfg["data"]["root"])
    D["static_raw"] = np.load(root / "static.npy")
    D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
    p = cfg["period"]
    i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
    end = min(D["end"], int(np.searchsorted(D["dates"], np.datetime64(p["val_end"]), side="right")))
    raw = np.concatenate([D["forcing"][i_train:int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right")):7], D["etp"][i_train:int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right")):7, :, None]], -1)
    norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
    del raw
    g, st = D["g"], D["st"]
    n_st = st["station_idx"].size
    sets = tg.upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0])
    days = pd.DatetimeIndex(D["days"][i_train:end])
    month_key = (days.year - days.year[0]) * 12 + days.month - 1
    n_months = int(month_key.max()) + 1
    month_days = np.bincount(month_key, minlength=n_months).astype(np.float64)
    dev = torch.device(args.device)
    model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    flux_keys = FLUX_KEYS + (("etr_groundwater",) if model.cell.config.groundwater_et_gate else ())  # part de l'ETR prise à la nappe, quand la porte existe
    names = ("precip", "etp") + flux_keys + STORE_NAMES
    acc = np.zeros((len(names), n_months, n_st))
    weight = np.zeros(n_st)
    loaded = model.load_state_dict(torch.load(args.model, map_location=dev), strict=False)
    assert not loaded.unexpected_keys, f"poids du point de reprise absents du modèle décrit par la configuration : {loaded.unexpected_keys}"
    model.eval()
    month_t = torch.tensor(np.asarray(month_key), device=dev)
    for group_ids in tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0)):
        b = tg.Batch(cfg, D, group_ids, dev, norm)
        pos = {int(n_): i for i, n_ in enumerate(b.global_nodes)}
        land = (b.area_km2 * (1.0 - b.f_water)).double().cpu().numpy()
        here = [s for s in range(n_st) if all(int(n_) in pos for n_ in sets[s])]
        if not here:
            del b
            continue
        W = np.zeros((len(here), len(b.global_nodes)))
        for k, s in enumerate(here):
            idx = [pos[int(n_)] for n_ in sets[s]]
            W[k, idx] = land[idx]
            weight[s] = W[k].sum()
        W_t = torch.tensor(W, device=dev)
        with torch.no_grad():
            state = tg.spinup(model, b, i_train, p.get("prediction_spinup_passes", p["spinup_passes"]))
            stores = state[0]
            laws = model.cell.static_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
            gates = None if model.cell.config.gru_reads_stores else model.cell.gate_terms(b.inputs[:end], laws.latent)
            chunk = model.cell.config.gate_chunk_days
            for lo in range(i_train, end, chunk):
                hi = min(lo + chunk, end)
                out, stores = model.cell.run(stores, b.precip[lo:hi], b.temp[lo:hi], b.etp[lo:hi], None if gates is None else gates[lo:hi], laws, b.pumping[lo:hi], keep_states=True, forcing=b.inputs[lo:hi])
                series = [b.precip[lo:hi], b.etp[lo:hi]] + [out[k] for k in flux_keys] + [out["storage"][..., i] for i in range(len(STORE_NAMES))]
                m = month_t[lo - i_train:hi - i_train]
                for i, s in enumerate(series):
                    per_day = s.double() @ W_t.T
                    acc[i][:, here] += torch.zeros(n_months, len(here), dtype=torch.float64, device=dev).index_add_(0, m, per_day).cpu().numpy()
        del b
    missing = int((weight == 0).sum())
    assert missing == 0, f"{missing} stations sans bassin complet dans un lot"
    acc /= weight[None, None, :] * month_days[None, :, None]
    months = pd.date_range(days[0], periods=n_months, freq="MS").to_numpy().astype("datetime64[D]")
    np.savez(args.out, values=acc.astype(np.float32), names=np.array(names), months=months, station_ids=np.array(D["ids"]))
    print(f"{len(names)} grandeurs, {n_months} mois ({str(months[0])} à {str(months[-1])}), {n_st} stations : {args.out}")


if __name__ == "__main__":
    main()
