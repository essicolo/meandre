"""Célérité apprise par tronçon d'un modèle de graphe à célérité apprise : distribution sur la province, part des tronçons collés aux bornes, lien de rang avec la pente.

Usage : python learned_celerity.py CONFIG MODELE SORTIE --data-root quebec-u --aux-root amont-u
Écrit SORTIE/celerite.csv (un tronçon par ligne) et imprime le résumé. Aucune simulation : seules les lois statiques sont évaluées.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_graph as tg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--aux-root", required=True)
    ap.add_argument("--device", default="cuda")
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
    dev = torch.device(args.device)
    model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.eval()
    assert model.learn_celerity, "modèle sans célérité apprise"
    g = D["g"]
    n_forcing = len(D["forcing_names"]) + 1
    norm = (torch.zeros(n_forcing), torch.ones(n_forcing))  # les lois statiques ne lisent pas le forçage
    rows = []
    with torch.no_grad():
        for group_ids in tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0)):
            b = tg.Batch(cfg, D, group_ids, dev, norm)
            laws = model.cell.static_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
            factor = model.celerity_factor(laws.latent).double().cpu().numpy()
            nodes = b.global_nodes
            rows.append(pl.DataFrame({"node": nodes, "facteur": factor, "celerite_m_s": factor * cfg["routing"]["celerity_m_s"], "longueur_m": g["reach_length_m"][nodes], "pente": g["slope_fraction"][nodes], "lac": g["is_lake"][nodes]}))
    t = pl.concat(rows).unique("node").sort("node")
    t = t.with_columns((pl.col("longueur_m") / pl.col("celerite_m_s") / 86400.0).alias("temps_parcours_j"))
    t.write_csv(out / "celerite.csv")
    bound = float(np.exp(cfg["routing"]["celerity_log_range"]))
    near = 0.99
    riv = t.filter(~pl.col("lac"))
    q = riv["celerite_m_s"].quantile
    print(f"célérité apprise, {riv.height} tronçons de rivière (lacs exclus), m/s : 5e centile {q(0.05):.2f}, quart {q(0.25):.2f}, médiane {q(0.5):.2f}, trois quarts {q(0.75):.2f}, 95e {q(0.95):.2f} ; célérité déclarée {cfg['routing']['celerity_m_s']}")
    print(f"tronçons collés aux bornes (facteur à moins de 1 % de 1/{bound:.1f} ou de {bound:.1f}) : bas {float((riv['facteur'] < near ** -1 / bound).mean()):.3f}, haut {float((riv['facteur'] > near * bound).mean()):.3f}")
    rank = riv.select(pl.corr(pl.col("celerite_m_s").rank(), pl.col("pente").rank())).item()
    print(f"corrélation de rang célérité-pente : {rank:.2f}")
    print(f"temps de parcours par tronçon, jours : médiane {riv['temps_parcours_j'].median():.3f}, 95e centile {riv['temps_parcours_j'].quantile(0.95):.3f}")


if __name__ == "__main__":
    main()
