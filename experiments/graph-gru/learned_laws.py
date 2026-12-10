"""Lois apprises par les cellules de masse, lues à poids figés sur tous les tronçons du domaine.

Chaque jour et chaque tronçon : entrée d'eau au sol (pluie et fonte), stock des cellules la veille, écoulement rapide, ETR et ETP, recharge, débit de base. Les sommes sont pondérées par l'aire de terre du tronçon. Quatre lois, par classe de stock des cellules la veille (mm) :
- part ruisselée le jour même de l'apport du jour : écart d'écoulement rapide entre le jour simulé et le même jour sans pluie depuis le même état (vidange du stock déjà présent retirée), rapporté à l'écart d'entrée ; jours d'entrée d'au moins 5 mm de mai à octobre, par classe d'entrée ;
- ETR / ETP, jours de juin à août d'ETP d'au moins 1 mm ;
- vidange des cellules par temps sec, Σ écoulement rapide / Σ stock (par jour), jours d'entrée sous 0,5 mm de juin à septembre ;
- flux moyens par mois (mm/j) : entrée, écoulement rapide, ETR, recharge, débit de base, stock des cellules et de la nappe (mm).

    python experiments/graph-gru/learned_laws.py config.toml modele.pt out_dir --data-root R --aux-root A --start 2003-01-01 --end 2021-12-31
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

STORE_EDGES_MM = [0.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0, float("inf")]
INFLOW_EDGES_MM = [5.0, 10.0, 20.0, 40.0, float("inf")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--aux-root", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-batches", type=int, default=None)  # test de coût
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg["data"]["root"] = args.data_root
    r_ = Path(args.aux_root)
    cfg["data"].update(auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b_med = float(pl.read_csv(cfg["data"]["recession_targets"])["b"].median())
    cfg["_groundwater_exponent"] = 1.0 / (2.0 - b_med)
    D = tg.load(cfg, "all", whole=True)
    root = Path(cfg["data"]["root"])
    D["static_raw"] = np.load(root / "static.npy")
    D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
    p = cfg["period"]
    i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
    i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
    i0 = int(np.searchsorted(D["dates"], np.datetime64(args.start)))
    i1 = int(np.searchsorted(D["dates"], np.datetime64(args.end), side="right"))
    g, st = D["g"], D["st"]
    up = np.unique(np.concatenate([n_ for _, n_ in tg.independent_groups(tg.upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0]))]))
    raw = np.concatenate([np.asarray(D["forcing"][i_train:i_train_end:7])[:, up], np.asarray(D["etp"][i_train:i_train_end:7])[:, up, None]], -1)
    norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
    del raw
    dev = torch.device(args.device)
    model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.eval()
    assert model.cell.config.mass_cells > 0, "lois écrites pour la variante à cellules de masse"
    months = torch.tensor(D["days"].month.to_numpy(), device=dev)
    store_edges = torch.tensor(STORE_EDGES_MM, device=dev)
    inflow_edges = torch.tensor(INFLOW_EDGES_MM, device=dev)
    n_s, n_i = len(STORE_EDGES_MM) - 1, len(INFLOW_EDGES_MM) - 1
    acc = {k: torch.zeros(n_s * n_i if k.startswith("storm") else n_s, dtype=torch.float64, device=dev) for k in ("storm_q", "storm_in", "storm_w", "et_r", "et_p", "et_w", "dry_q", "dry_s", "dry_w")}
    monthly = torch.zeros(12, 8, dtype=torch.float64, device=dev)  # poids, entrée, rapide, ETR, ETP, recharge, base, stock des cellules ; la nappe à part
    ground_month = torch.zeros(12, dtype=torch.float64, device=dev)
    batches = tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0))[:args.max_batches]
    chunk = model.cell.config.gate_chunk_days
    p_channel = D["forcing_names"].index("P")  # canal de la pluie dans l'entrée centrée-réduite de la GRU
    zero_precip = float(-norm[0][p_channel] / norm[1][p_channel])
    for k, group_ids in enumerate(batches):
        t0 = time.time()
        b = tg.Batch(cfg, D, group_ids, dev, norm)
        weight = (b.area_km2 * (1.0 - b.f_water)).double()
        with torch.no_grad():
            state = tg.spinup(model, b, i_train, p.get("prediction_spinup_passes", p["spinup_passes"]))
            _, _, state, _ = tg.simulate(model, b, i_train, i0, state=state, grad=False)  # jusqu'au début de la période lue
            stores = state[0]
            laws = model.cell.static_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
            for lo in range(i0, i1, chunk):
                hi = min(lo + chunk, i1)
                cells_before = stores[:, 2:2 + model.cell.config.mass_cells].sum(-1)
                days_out, q_dry, in_dry = [], [], []
                for d in range(lo, hi):  # chaque jour deux fois depuis le même état : tel quel, et sans pluie (forçage de la GRU compris)
                    o_d, new = model.cell.run(stores, b.precip[d:d + 1], b.temp[d:d + 1], b.etp[d:d + 1], None, laws, b.pumping[d:d + 1], keep_states=True, forcing=b.inputs[d:d + 1])
                    f0 = b.inputs[d:d + 1].clone()
                    f0[..., p_channel] = zero_precip
                    o_0, _ = model.cell.run(stores, torch.zeros_like(b.precip[d:d + 1]), b.temp[d:d + 1], b.etp[d:d + 1], None, laws, b.pumping[d:d + 1], keep_states=False, forcing=f0)
                    days_out.append(o_d)
                    q_dry.append(o_0["q_fast"])
                    in_dry.append(o_0["melt"])
                    stores = new
                o = {key: torch.cat([x[key] for x in days_out]) for key in days_out[0]}
                q_dry, in_dry = torch.cat(q_dry), torch.cat(in_dry)
                s_prev = torch.cat([cells_before[None], o["storage"][:-1, :, 1]], 0)
                inflow = b.precip[lo:hi] - o["snowfall"] + o["melt"]
                etp = b.etp[lo:hi].clamp(min=0.0)
                m = months[lo:hi][:, None].expand_as(inflow)
                w = weight[None, :].expand_as(inflow)
                sb = torch.bucketize(s_prev.contiguous(), store_edges[1:-1])
                ib = torch.bucketize(inflow.contiguous(), inflow_edges[1:-1])
                storm = (inflow >= INFLOW_EDGES_MM[0]) & (m >= 5) & (m <= 10)
                idx = (sb * n_i + ib)[storm]
                acc["storm_q"].index_add_(0, idx, (w * (o["q_fast"] - q_dry))[storm].double())  # écoulement rapide dû à l'apport du jour, vidange du stock déjà présent retirée
                acc["storm_in"].index_add_(0, idx, (w * (inflow - in_dry))[storm].double())
                acc["storm_w"].index_add_(0, idx, w[storm])
                summer = (m >= 6) & (m <= 8) & (etp >= 1.0)
                acc["et_r"].index_add_(0, sb[summer], (w * o["etr"])[summer].double())
                acc["et_p"].index_add_(0, sb[summer], (w * etp)[summer].double())
                acc["et_w"].index_add_(0, sb[summer], w[summer])
                dry = (inflow < 0.5) & (m >= 6) & (m <= 9) & (s_prev > 0.0)
                acc["dry_q"].index_add_(0, sb[dry], (w * o["q_fast"])[dry].double())
                acc["dry_s"].index_add_(0, sb[dry], (w * s_prev)[dry].double())
                acc["dry_w"].index_add_(0, sb[dry], w[dry])
                mi = (m - 1).reshape(-1)
                for c, v in enumerate((torch.ones_like(inflow), inflow, o["q_fast"], o["etr"], etp, o["recharge"], o["q_base"], s_prev)):
                    monthly[:, c].index_add_(0, mi, (w * v).reshape(-1).double())
                ground_month.index_add_(0, mi, (w * o["storage"][:, :, 3]).reshape(-1).double())
        tg.log(f"lot {k + 1}/{len(batches)} : {b.n} tronçons, {time.time() - t0:.0f} s")
        del b
    a = {k: v.cpu().numpy() for k, v in acc.items()}
    labels = [f"{STORE_EDGES_MM[i]:g}-{STORE_EDGES_MM[i + 1]:g}" for i in range(n_s)]
    in_labels = [f"{INFLOW_EDGES_MM[i]:g}-{INFLOW_EDGES_MM[i + 1]:g}" for i in range(n_i)]
    total_w = float(monthly[:, 0].sum())
    rows = []
    for i in range(n_s):
        row = {"stock_mm": labels[i], "part_des_jours_ete": round(float(a["et_w"][i] / max(a["et_w"].sum(), 1e-9)), 3), "etr_sur_etp_ete": round(float(a["et_r"][i] / a["et_p"][i]), 3) if a["et_p"][i] > 0 else None, "vidange_seche_par_jour": round(float(a["dry_q"][i] / a["dry_s"][i]), 4) if a["dry_s"][i] > 0 else None}
        for j in range(n_i):
            c = i * n_i + j
            row[f"ruisselle_{in_labels[j]}"] = round(float(a["storm_q"][c] / a["storm_in"][c]), 3) if a["storm_w"][c] > total_w * 1e-6 else None
        rows.append(row)
    laws_tab = pl.DataFrame(rows)
    mo = monthly.cpu().numpy()
    gm = ground_month.cpu().numpy()
    month_tab = pl.DataFrame({"mois": np.arange(1, 13), **{name: np.round(mo[:, c] / mo[:, 0], 3) for c, name in enumerate(("poids", "entree_mm_j", "rapide_mm_j", "etr_mm_j", "etp_mm_j", "recharge_mm_j", "base_mm_j", "stock_cellules_mm")) if c > 0}, "stock_nappe_mm": np.round(gm / mo[:, 0], 1)})
    print(f"Lois apprises, {args.start} à {args.end}, {len(batches)} lots, sommes pondérées par l'aire de terre des tronçons")
    with pl.Config(tbl_cols=-1, tbl_width_chars=300, tbl_rows=20):
        print(laws_tab)
        print(month_tab)
    laws_tab.write_csv(out / "lois.csv")
    month_tab.write_csv(out / "mois.csv")


if __name__ == "__main__":
    main()
