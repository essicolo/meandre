"""Le couplage nappe-colonne (`groundwater.water_table_coupling`) doit agir sur la simulation.

Écrit le 2026-11-19. Le facteur de gradient du drainage profond était calculé chaque jour mais lu
seulement par les paramètres statiques du sol, bâtis avant le premier jour : deux simulations avec
et sans couplage donnaient un débit identique au bit près.
"""
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case


def simulate(coupling: float) -> torch.Tensor:
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
    # Lit de rivière peu profond : la nappe remonte à la base du sol, le gradient doit tomber.
    model.vertical_column.enable_free_water_table(z_riv=1.5, coupling=coupling)
    with torch.no_grad():
        return model.simulate(**synthetic_case())[0]


def test_coupling_changes_the_flow():
    assert not torch.equal(simulate(0.0), simulate(1.0))
