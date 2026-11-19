"""Rejoue le pilote régional à poids figés avec une impulsion sur un seul puits.

Site io-eau X2047147, MONT00358, à 20,65 m du tronçon cartographié.
Du 1er au 7 août 2022 inclus, retrait supplémentaire de 15,5 L/s. Les autres
sources et les rejets gardent leurs valeurs historiques. La modification porte
uniquement sur les tenseurs en mémoire de cette passe.
"""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meandre.cli import main
from meandre.run.territory_data import load_region


def with_pulse(*args, **kwargs):
    region = load_region(*args, **kwargs)
    if region["name"] != "mont":
        raise ValueError("L'impulsion est définie en Montérégie.")
    nodes = np.flatnonzero(np.asarray(region["node_ids"]) == 358)
    days = np.asarray(region["times"], dtype="datetime64[D]")
    indices = np.flatnonzero((days >= np.datetime64("2022-08-01")) &
                             (days <= np.datetime64("2022-08-07")))
    if nodes.size != 1 or indices.size != 7:
        raise ValueError("Le tronçon ou les sept jours de pompage sont absents.")
    withdrawals = region["train_data"].withdrawals
    values = withdrawals.net_gw[indices[0]:indices[-1]+1, int(nodes[0])]
    if not (values < 0).all():
        raise ValueError("Le tronçon doit porter un prélèvement souterrain historique.")
    print(f"[puits] retrait souterrain historique moyen du tronçon {values.mean().item():.6f} m³/s")
    values.sub_(0.0155)
    return region


if __name__ == "__main__":
    with patch("meandre.run.territory_data.load_region", with_pulse):
        main()
