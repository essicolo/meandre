"""Réunit les entraînements de `seed_fold_ensemble.py` en séries par graine, en moyennes et en ensembles, pour les stations vues et pour les stations jamais vues.

Pour chaque graine : `full-s<g>.npz`, débit simulé par le modèle entraîné sur toutes les stations ; `oof-s<g>.npz`, débit de chaque station simulé par le modèle du pli qui l'a écartée, donc jamais vue. `full-mean.npz` et `oof-mean.npz` sont les moyennes des graines, sorties déterministes de l'ensemble : aucune graine n'est retenue seule. `ensemble-full.npz` et `ensemble-oof.npz` portent les membres au format de `ensemble_judge.py`. `all-held.csv` marque toutes les stations comme écartées, pour ajuster la tête des stations jamais vues sur `oof-mean.npz`.

Les sources des séries sont déclarées dans `[assemble] sources` : `training`, les séries de validation de l'entraînement (`series-eXX.npz`, jusqu'à la fin de la validation) ; `province`, les débits aux stations de la passe provinciale (`province/stations-2001-2024.npz`, de `seed_fold_province.py`). Chaque source s'assemble dans `assemblage-<source>` avec les graines dont les six entraînements ont produit cette source ; le nombre de graines est écrit dans les étiquettes et imprimé, pour qu'un assemblage partiel (essai de la chaîne) ne passe pas pour l'ensemble complet.

Usage : seed_fold_assemble.py recette.toml sortie-ensemble
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ec, fc, ac = rc["ensemble"], rc["folds"], rc["assemble"]
root = Path(sys.argv[2])
folds = pd.read_csv(root / "plis.csv")
run_names = ["all"] + [f"{fc['prefix']}-{k}" for k in range(fc["count"])]


def series_path(run, source):
    return run / f"series-e{ec['epochs']:02d}.npz" if source == "training" else run / "province" / "stations-2001-2024.npz"


def assemble(source, seeds):
    out = root / f"assemblage-{source}"
    out.mkdir(parents=True, exist_ok=True)
    ref = np.load(series_path(root / f"all-s{seeds[0]}", source), allow_pickle=True)
    ids = [str(s) for s in ref["station_ids"]]
    assert folds["station"].tolist() == ids
    fold_of = folds["pli"].to_numpy()
    full, oof = [], []
    for seed in seeds:
        z = np.load(series_path(root / f"all-s{seed}", source), allow_pickle=True)
        assert [str(s) for s in z["station_ids"]] == ids and np.array_equal(z["dates"], ref["dates"])
        full.append(z["q_sim"].astype(np.float32))
        q = np.full_like(full[-1], np.nan)
        for k in range(fc["count"]):
            zk = np.load(series_path(root / f"{fc['prefix']}-{k}-s{seed}", source), allow_pickle=True)
            assert [str(s) for s in zk["station_ids"]] == ids and np.array_equal(zk["dates"], ref["dates"])
            q[:, fold_of == k] = zk["q_sim"][:, fold_of == k]
        assert np.isfinite(q).any(0).all(), "une station sans simulation hors pli"
        oof.append(q)
        for name, qq in (("full", full[-1]), ("oof", q)):
            np.savez_compressed(out / f"{name}-s{seed}.npz", dates=ref["dates"], station_ids=np.array(ids), q_sim=qq, q_obs=ref["q_obs"])
    for name, members in (("full", np.stack(full)), ("oof", np.stack(oof))):
        mean = members.mean(0)
        np.savez_compressed(out / f"{name}-mean.npz", dates=ref["dates"], station_ids=np.array(ids), q_sim=mean, q_obs=ref["q_obs"])
        np.savez_compressed(out / f"ensemble-{name}.npz", dates=ref["dates"], station_ids=np.array(ids), q_members=members[None], labels=np.array([f"{len(seeds)} graines, {'stations vues' if name == 'full' else 'stations jamais vues'}"]), q_mean=mean)
    pd.DataFrame({"ecartee": True}, index=pd.Index(ids, name="station")).to_csv(out / "all-held.csv")
    print(f"{out} : {len(seeds)} graines, {len(ref['dates'])} jours, {len(ids)} stations, source {source}")


for source in ac["sources"]:
    seeds = [g for g in ec["seeds"] if all(series_path(root / f"{r}-s{g}", source).exists() for r in run_names)]
    if seeds:
        assemble(source, seeds)
    else:
        print(f"source {source} : aucune graine complète")
