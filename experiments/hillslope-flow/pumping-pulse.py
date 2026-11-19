"""Impulsion de pompage sur la nappe de la recette provinciale, sans routage.

Deux colonnes initialement à l'équilibre, l'une à nappe haute et l'autre à
nappe basse. Le témoin de chaque colonne reçoit exactement la même recharge.
"""
from pathlib import Path
import sys
import tomllib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meandre.vertical.water_table import WaterTable


def main():
    with (ROOT / ".runs/quebec/recipe.toml").open("rb") as stream:
        water = tomllib.load(stream)["groundwater"]
    table = WaterTable(n_substep=4, exponent=water["exponent"])
    head = torch.tensor([2., 2., 0.5, 0.5], dtype=torch.float64)
    bed = torch.full_like(head, water["river_depth_m"])
    reference = torch.full_like(head, water["reference_head_m"])
    conductance = torch.full_like(head, water["conductance"])
    yield_ = torch.full_like(head, water["specific_yield"])
    recharge = conductance * (head / reference).pow(water["exponent"])
    pulse = torch.tensor([0., 0.001, 0., 0.001], dtype=head.dtype)
    z = bed - head
    differences = []
    for day in range(365):
        z, flow, _ = table(z, recharge, yield_, conductance, bed, reference,
                           withdrawal=pulse if day < 7 else None)
        differences.append((1000 * (flow[::2] - flow[1::2])).numpy())
    response = np.stack(differences)
    missing_storage = (1000 * yield_[::2] * (z[1::2] - z[::2])).numpy()
    np.testing.assert_allclose(response.sum(axis=0) + missing_storage, 7., atol=1e-8)
    for i in (0, 1):
        print(f"Charge initiale {head[2*i]:.1f} m, pic de baisse du débit de base "
              f"{response[:, i].max():.3f} mm/j au jour {response[:, i].argmax()+1}, "
              f"baisse cumulée à 30 jours {response[:30, i].sum():.2f} mm, "
              f"à 365 jours {response[:, i].sum():.2f} mm sur 7 mm pompés.")


if __name__ == "__main__":
    main()
