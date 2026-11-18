"""Une simulation coupée en blocs doit rendre le débit de la simulation continue.

Écrit le 2026-11-18. L'entraînement découpe les années en blocs et appelle `simulate` une fois par
bloc avec `continue_state`. Le débit sortant de la veille et la file de l'hydrogramme de versant
repartaient de zéro à chaque appel : l'eau en transit dans le réseau était détruite à chaque bloc,
et le débit du premier jour du second bloc s'écartait de moitié de celui de la simulation continue.
"""
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case

CUT = 75


def two_blocks(model, case):
    first = dict(case, forcing=case["forcing"][:CUT], day_of_year=case["day_of_year"][:CUT])
    flow_1, state_1 = model.simulate(**first)
    second = dict(case, forcing=case["forcing"][CUT:], day_of_year=case["day_of_year"][CUT:], initial_state=state_1)
    flow_2, _ = model.simulate(**second, continue_state=True)
    return torch.cat([flow_1, flow_2])


@pytest.mark.parametrize("routing_mode", ["level", "operator", "operator-lagged"])
@pytest.mark.parametrize("hillslope_kernel", [False, True])
def test_two_blocks_equal_one(routing_mode, hillslope_kernel):
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, routing_mode=routing_mode)
    if hillslope_kernel:
        model.set_hgm_kernel(torch.tensor([0.2, 0.5, 0.2, 0.1]).repeat(6, 1))
    case = synthetic_case()
    with torch.no_grad():
        continuous = model.simulate(**case)[0]
        cut = two_blocks(model, case)
    assert continuous[CUT:].max() > 0.1, "le banc ne produit pas de débit après la coupure"
    assert torch.equal(cut, continuous), f"écart maximal {float((cut - continuous).abs().max()):.3g} m3/s, au jour {int((cut - continuous).abs().max(1).values.argmax())}"


def test_a_fresh_simulation_does_not_inherit_the_previous_one():
    """Sans `continue_state`, un appel repart d'un réseau vide, quel que soit l'appel précédent."""
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case()
    with torch.no_grad():
        first = model.simulate(**case)[0]
        second = model.simulate(**case)[0]
    assert torch.equal(first, second)
