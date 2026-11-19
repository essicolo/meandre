"""Banc du routage par temps de parcours (`routing.scheme = "travel_time"`), écrit le 2026-11-18.

Une impulsion injectée en tête d'une chaîne de tronçons de longueurs connues doit arriver à
l'exutoire, en centre de masse, à la somme des longueurs divisée par la célérité, avec sa masse.
Le schéma antérieur (« muskingum ») ne lisait aucune longueur : le même banc y montre un retard qui
ne dépend que de K, nul sous 7,5 h.
"""
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.routing.graph import synthetic_linear_graph
from meandre.routing.message_passing import RoutingLayer
from meandre.routing.withdrawals import WithdrawalData
from meandre.utils import settings

N_REACHES = 40
N_DAYS = 250
CELERITY = 1.0  # m/s
MODES = ["level", "operator", "operator-lagged"]


def reach_lengths() -> torch.Tensor:
    """Longueurs de 0,3 à 20 km, l'étendue des rivières de l'Outaouais."""
    return 300.0 + 19700.0 * torch.rand(N_REACHES, generator=torch.Generator().manual_seed(0))


def outlet_response(mode: str, scheme: str, travel_seconds: torch.Tensor, upstream_input: torch.Tensor | None = None) -> torch.Tensor:
    """Débit à l'exutoire pour une impulsion d'un jour (1 m3/s) au premier tronçon."""
    graph = synthetic_linear_graph(N_REACHES)
    layer = RoutingLayer(routing_mode=mode, scheme=scheme)
    no_withdrawal = WithdrawalData.zeros(N_DAYS, N_REACHES)
    weight = torch.full((N_REACHES,), 0.2)
    previous = torch.zeros(N_REACHES)
    outlet = []
    for day in range(N_DAYS):
        lateral = torch.zeros(N_REACHES)
        if day == 0:
            lateral[0] = 1.0 if upstream_input is None else upstream_input
        flow, _, _ = layer(lateral, graph, previous, no_withdrawal, day, travel_seconds, weight)
        outlet.append(flow[-1])
        previous = flow
    return torch.stack(outlet)


def centre_of_mass_days(series: torch.Tensor) -> float:
    return float((series * torch.arange(series.shape[0])).sum() / series.sum())


@pytest.mark.parametrize("mode", MODES)
def test_pulse_arrives_at_length_over_celerity(mode):
    lengths = reach_lengths()
    response = outlet_response(mode, "travel_time", lengths / CELERITY)
    expected_days = float(lengths.sum() / CELERITY / 86400.0)
    assert abs(float(response.sum()) - 1.0) < 1e-4, "la masse de l'impulsion n'est pas conservée"
    assert abs(centre_of_mass_days(response) - expected_days) < 1e-2 * expected_days, f"centre de masse {centre_of_mass_days(response):.3f} j, attendu {expected_days:.3f} j"


@pytest.mark.parametrize("mode", MODES)
def test_delay_follows_reach_length(mode):
    """Des tronçons deux fois plus longs retardent l'impulsion deux fois plus, sans seuil ni saut."""
    lengths = reach_lengths()
    short = centre_of_mass_days(outlet_response(mode, "travel_time", lengths / CELERITY))
    long = centre_of_mass_days(outlet_response(mode, "travel_time", 2.0 * lengths / CELERITY))
    assert abs(long / short - 2.0) < 1e-2


@pytest.mark.parametrize("mode", MODES)
def test_outlet_gradient_reaches_the_headwater_and_the_travel_time(mode):
    lengths = (reach_lengths() / CELERITY).requires_grad_(True)
    pulse = torch.tensor(1.0, requires_grad=True)
    response = outlet_response(mode, "travel_time", lengths, pulse)
    (response * torch.arange(N_DAYS)).sum().backward()
    assert float(pulse.grad) > 0.0, "l'exutoire ne transmet aucun gradient à l'apport de tête"
    assert bool((lengths.grad > 0.0).all()), "un temps de parcours plus long doit retarder l'arrivée, sur chaque tronçon"


def test_the_former_scheme_ignores_length():
    """Constat qui motive le schéma : sous « muskingum », K = 6 h par tronçon ne retarde rien."""
    response = outlet_response("operator-lagged", "muskingum", torch.full((N_REACHES,), 6.0 * 3600.0))
    assert centre_of_mass_days(response) < 1e-6


def test_model_sets_travel_time_from_graph_lengths():
    """Dans le modèle, le temps de transfert de chaque rivière vaut longueur / célérité, modulé par le champ d'un facteur exp(±1,5) au plus ; l'exutoire prend la longueur médiane."""
    settings.override("routing.scheme", "travel_time", force=True)
    try:
        torch.manual_seed(0)
        model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
        case = synthetic_case()
        lengths = torch.tensor([500.0, 2000.0, 4000.0, 8000.0, 16000.0])
        case["graph"].edge_attr[:, 0] = lengths
        with torch.no_grad():
            model.simulate(**case)
            hours = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor()).K_musk_hours
        expected = torch.cat([lengths, lengths.median().reshape(1)]) / CELERITY / 3600.0
        ratio = hours / expected
        assert bool(((ratio > 0.22) & (ratio < 4.5)).all()), f"temps de transfert hors de la modulation permise : {ratio.tolist()}"
        assert model.routing.muskingum.n_substeps == 1
    finally:
        settings.override("routing.scheme", "muskingum", force=True)


def test_declared_celerity_scales_the_travel_time():
    """`routing.celerity_m_per_s` : à célérité déclarée deux fois plus faible, le temps de transfert de chaque rivière double."""
    def hours(celerity):
        settings.override("routing.scheme", "travel_time", force=True)
        settings.override("routing.celerity_m_per_s", celerity, force=True)
        try:
            torch.manual_seed(0)
            model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
            case = synthetic_case()
            case["graph"].edge_attr[:, 0] = torch.tensor([500.0, 2000.0, 4000.0, 8000.0, 16000.0])
            with torch.no_grad():
                model.simulate(**case)
                return model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor()).K_musk_hours
        finally:
            settings.override("routing.scheme", "muskingum", force=True)
            settings.override("routing.celerity_m_per_s", 1.0, force=True)
    assert torch.allclose(hours(0.5), 2.0 * hours(1.0), rtol=1e-4)
