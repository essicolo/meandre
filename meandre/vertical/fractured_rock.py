"""Roc fracturé sous le profil de sol (`groundwater.fractured_rock`, 2026-11-28).

Avec le profil jusqu'au roc, la base de la couche 3 était fermée : toute l'eau infiltrée et non évaporée sortait latéralement par la couche 3, si bien qu'une couche épaisse produisait un débit de base fort et régulier et que l'entraînement amincissait le profil (R687, R688). Ici la couche 3 percole vers une couche de roc fracturé d'épaisseur b (sortie `rock_layer_thickness` du champ ; l'aquifère régional des rapports PACES est le roc fracturé des trente à soixante premiers mètres), de porosité de drainage n et de conductivité K tirées de la lithologie du SIGEOM (`groundwater.rock_table`). Le stock S (mm) vaut au plus 1000 n b ; la nappe du roc se tient à h = S / (1000 n) au-dessus de sa base. La percolation garde son gradient tant que le roc n'est pas plein, dans la proportion 1 − S / S_max de son épaisseur non saturée, et cesse quand il l'est : la nappe remonte alors dans la couche 3. Le roc se vide vers la rivière par la loi de Dupuit-Forchheimer de la couche 3 (`base_dupuit`), q = f K h (sin β + 2 h / L) / L, f le facteur de versant du champ.
"""
from __future__ import annotations

import torch
from torch import Tensor


def capacity_mm(porosity: Tensor, thickness: Tensor) -> Tensor:
    """Stock maximal du roc fracturé, en mm : 1000 n b."""
    return 1000.0 * porosity * thickness


def percolation_gradient(storage: Tensor, porosity: Tensor, thickness: Tensor) -> Tensor:
    """Part du gradient de percolation gardée par la couche 3 au-dessus du roc : 1 − S / S_max, part non saturée du roc, de 1 (roc vide) à 0 (roc plein)."""
    return torch.clamp(1.0 - storage / torch.clamp(capacity_mm(porosity, thickness), min=1e-9), 0.0, 1.0)


def step(storage: Tensor, recharge: Tensor, porosity: Tensor, thickness: Tensor, k_lateral: Tensor, sin_slope: Tensor, length: Tensor, withdrawal: Tensor | None = None, n_substep: int = 4, dt: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    """Un pas du roc fracturé. Unités : stocks et flux en mm (par pas), K en m/j, longueurs en m.

    La recharge entre au début du pas ; l'excédent au-delà de S_max ressort aussitôt vers la rivière (exfiltration). Le débit latéral est calculé sur n_substep sous-pas, chacun borné par le stock. Un prélèvement (positif quand on retire) est borné par le stock ; un rejet (négatif) entre sans borne, son excédent ressortant comme la recharge.

    Returns:
        storage_new: stock en fin de pas (mm).
        baseflow: écoulement vers la rivière sur le pas, exfiltration comprise (mm).
        taken: prélèvement réellement satisfait (mm, positif quand on retire).
    """
    cap = capacity_mm(porosity, thickness)
    s = storage + recharge
    taken = torch.zeros_like(s)
    if withdrawal is not None:
        taken = torch.minimum(withdrawal, s)
        s = s - taken
    overflow = torch.clamp(s - cap, min=0.0)
    s = s - overflow
    baseflow = overflow
    sub = dt / n_substep
    length = torch.clamp(length, min=1.0)
    for _ in range(n_substep):
        h = s / (1000.0 * torch.clamp(porosity, min=1e-9))
        q = 1000.0 * k_lateral * h * (sin_slope + 2.0 * h / length) / length * sub
        q = torch.minimum(q, s)
        s = s - q
        baseflow = baseflow + q
    return s, baseflow, taken
