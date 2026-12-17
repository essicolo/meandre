"""Passe à poids figés où une part fixe de la demande d'évaporation que les cellules ne satisfont pas est prise à la nappe (porte `groundwater_et_gate` de la cellule, ajoutée à un modèle entraîné sans elle) : la prise d'évaporation dans la nappe rend-elle au minimum d'été sa réponse à l'ETP de l'été ?

La porte est une sortie de plus de la GRU, de poids nuls et de biais logit(part) : sa valeur est la part déclarée, partout et tous les jours. Pour chaque course de la recette et chaque part, simulation de `train_start` à `val_end` (la période d'évaluation finale n'est pas simulée), mise en régime des passes hors entraînement (`prediction_spinup_passes`) ; écrit la moyenne des courses par part, `serie-part-<a>.npz` (q_sim, q_obs, dates, station_ids), au format des séries d'entraînement. `rate_factor` multiplie en plus la vitesse de vidange de la nappe de chaque tronçon ; une liste de facteurs donne une série par facteur et par part, `serie-part-<a>-vitesse-<f>.npz`. `spinup_passes`, s'il est donné, remplace le nombre de passes de mise en régime de la configuration. Avec `write_each_run`, écrit aussi la série de chaque course, `<course>-part-<a>.npz`. Part 0 : porte absente, le modèle tel qu'entraîné.

    python experiments/graph-gru/groundwater_et_probe.py recette.toml dossier_de_sortie
"""
import dataclasses
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402


def main():
    rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["probe"]
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    root = Path(rc["data_root"])
    dev = torch.device(rc["device"])
    sums = {}
    factors = rc["rate_factor"] if isinstance(rc["rate_factor"], list) else [rc["rate_factor"]]
    many = isinstance(rc["rate_factor"], list)
    for run in rc["runs"]:
        run = Path(run)
        cfg = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        cfg["data"].update(root=str(root), auxiliary=str(root / "auxiliaires"), recession_targets=str(root / "cibles-rivieres.csv"), bench_folds=str(root / "bench-folds"))
        cfg["_groundwater_exponent"] = 1.0 / (2.0 - float(pl.read_csv(root / "cibles-rivieres.csv")["b"].median()))
        D = tg.load(cfg, "all")
        D["static_raw"] = np.load(root / "static.npy")
        D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
        D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
        p = cfg["period"]
        i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
        i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
        end = min(D["end"], int(np.searchsorted(D["dates"], np.datetime64(p["val_end"]), side="right")))
        raw = np.concatenate([D["forcing"][i_train:i_train_end:7], D["etp"][i_train:i_train_end:7, :, None]], -1)
        norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
        del raw
        model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
        loaded = model.load_state_dict(torch.load(run / f"modele-e{rc['epoch']:02d}.pt", map_location=dev), strict=False)
        assert not loaded.unexpected_keys, f"poids du point de reprise absents du modèle décrit par la configuration : {loaded.unexpected_keys}"
        model.eval()
        config, head = model.cell.config, model.cell.gate_head
        base_laws = model.cell.static_laws

        factor = {"value": 1.0}

        def scaled_laws(*a, **k):  # vitesse de vidange de la nappe multipliée par le facteur courant (1 : inchangée)
            laws = base_laws(*a, **k)
            laws.groundwater_rate = laws.groundwater_rate * factor["value"]
            return laws
        model.cell.static_laws = scaled_laws
        for f, a in [(f, a) for f in factors for a in rc["fractions"]]:
            factor["value"] = f
            key = a if not many else (a, f)
            if a > 0:
                gated = torch.nn.Linear(head.in_features, head.out_features + 1).to(dev)
                with torch.no_grad():
                    gated.weight.zero_()
                    gated.weight[:-1].copy_(head.weight)
                    gated.bias[:-1].copy_(head.bias)
                    gated.bias[-1] = math.log(a / (1.0 - a)) if a < 1 else rc["full_fraction_logit"]
                model.cell.gate_head, model.cell.config = gated, dataclasses.replace(config, groundwater_et_gate=True)
            else:
                model.cell.gate_head, model.cell.config = head, config
            q = np.full((end, len(D["ids"])), np.nan)
            with torch.no_grad():
                for group_ids in tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0)):
                    b = tg.Batch(cfg, D, group_ids, dev, norm)
                    state = tg.spinup(model, b, i_train, rc.get("spinup_passes", p.get("prediction_spinup_passes", p["spinup_passes"])))  # `spinup_passes` de la recette : mise en régime imposée (celle de l'entraînement, par exemple) ; sinon celle des passes de prévision
                    q_sim, _, _, _ = tg.simulate(model, b, i_train, end, state=state, grad=False)
                    q[i_train:end, b.stations] = q_sim.cpu().numpy()
                    del b
            sums.setdefault(key, []).append(q)
            suffix = f"-vitesse-{f:g}" if many else ""
            if rc["write_each_run"]:  # série de chaque course, pour assembler les stations jamais vues des plis
                np.savez_compressed(out / f"{run.name}-part-{a:g}{suffix}.npz", q_sim=q.astype(np.float32), dates=D["dates"][:end], station_ids=np.array(D["ids"]))
            print(f"{run.name} part {a} vitesse × {f:g} : fait", flush=True)
        model.cell.gate_head, model.cell.config = head, config
        model.cell.static_laws = base_laws
    q_obs = D["st"]["q_obs"][:end].astype(np.float32)
    for key, qs in sums.items():
        name = f"serie-part-{key[0]:g}-vitesse-{key[1]:g}.npz" if many else f"serie-part-{key:g}.npz"
        np.savez_compressed(out / name, q_sim=np.mean(qs, axis=0).astype(np.float32), q_obs=q_obs, dates=D["dates"][:end], station_ids=np.array(D["ids"]))
    print(f"{len(sums)} parts, {len(rc['runs'])} courses : {out}")


if __name__ == "__main__":
    main()
