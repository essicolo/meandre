"""Quelles sorties du champ spatial le débit lit-il (2026-11-17, registre R573).

Le champ produit une trentaine de sorties par tronçon, mais la physique en vigueur n'en lit qu'une
partie : une option remplacée (réservoir par la nappe libre, récession par un processus déclaré,
plafond appris par une table) laisse sa sortie dans le champ, apprise par personne. La liste ne
s'écrit pas à la main, elle se mesure : une sortie que rien ne lit reçoit un gradient exactement nul
du débit simulé. `flow_gradient_by_output` rend ce gradient par sortie pour un modèle et une
simulation donnés, `synthetic_case` fournit une simulation de quelques tronçons, de l'hiver à l'été,
qui exerce la neige, le gel, le sol et le routage sans aucune donnée.
"""
from __future__ import annotations

import dataclasses

import torch

from meandre.routing.graph import synthetic_linear_graph
from meandre.routing.withdrawals import WithdrawalData
from meandre.spatial.field_network import SpatialParams
from meandre.spatial.territorial import TerritorialFeatures
from meandre.utils.state import HydroState


def synthetic_case(n_nodes: int = 6, n_days: int = 150, seed: int = 0) -> dict:
    """Arguments de `HydroModel.simulate` pour un petit domaine fabriqué : chaîne linéaire de tronçons,
    température qui monte de −12 à +18 °C (accumulation puis fonte), pluie tous les jours."""
    generator = torch.Generator().manual_seed(seed)
    temperature = -12.0 + 30.0 * torch.arange(n_days, dtype=torch.float32) / n_days
    forcing = torch.zeros(n_days, n_nodes, 6)
    forcing[:, :, 0] = torch.rand(n_days, n_nodes, generator=generator) * 8.0
    forcing[:, :, 1] = temperature[:, None] - 4.0
    forcing[:, :, 2] = temperature[:, None] + 4.0
    forcing[:, :, 3] = 8.0
    forcing[:, :, 4] = 2.0
    forcing[:, :, 5] = 0.6
    territorial = TerritorialFeatures.zeros(n_nodes=n_nodes, n_features=17)
    territorial.physical["area_km2_physical"] = torch.ones(n_nodes) * 10.0
    territorial.physical["area_km2_local"] = torch.ones(n_nodes) * 2.0
    territorial.physical["slope_fraction"] = torch.ones(n_nodes) * 0.02
    return dict(forcing=forcing, initial_state=HydroState.zeros(n_nodes), graph=synthetic_linear_graph(n_nodes, tau_days=1), node_coords=torch.randn(n_nodes, 2, generator=generator), territorial=territorial, withdrawals=WithdrawalData.zeros(n_days, n_nodes), day_of_year=torch.arange(n_days) % 365 + 1)


def flow_gradient_by_output(model, seed: int = 0, **simulation) -> dict[str, float]:
    """Somme des valeurs absolues du gradient d'une fonctionnelle du débit simulé par rapport à
    chaque sortie brute du champ. La fonctionnelle pondère chaque jour et chaque tronçon par un poids
    tiré au hasard, pour qu'un paramètre qui ne déplace que le calendrier du débit soit vu aussi.
    Zéro exact : rien de ce que la simulation exécute ne lit cette sortie."""
    encoder = model.spatial_encoder
    previous = getattr(encoder, "capture_raw", False)
    encoder.capture_raw = True
    encoder.raw_capture = []
    try:
        flow = model.simulate(**simulation)[0]
        weights = torch.rand(flow.shape, generator=torch.Generator().manual_seed(seed)).to(flow)
        (flow * weights).sum().backward()
        gradients = [raw.grad for raw in encoder.raw_capture if raw.grad is not None]
    finally:
        encoder.capture_raw = previous
        encoder.raw_capture = []
        model.zero_grad(set_to_none=True)
    total = torch.stack(gradients).sum(0).abs().sum(0)
    names = [field.name for field in dataclasses.fields(SpatialParams)]
    return dict(zip(names, total.tolist()))


def unread_outputs(model, **simulation) -> list[str]:
    """Sorties du champ que la simulation ne lit pas (gradient du débit exactement nul)."""
    return [name for name, value in flow_gradient_by_output(model, **simulation).items() if value == 0.0]
