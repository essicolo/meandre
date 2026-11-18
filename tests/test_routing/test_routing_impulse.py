"""Impulsion dans une chaîne de tronçons de longueurs connues (chantier 11a).

Le centre de masse de l'onde injectée au nœud amont doit arriver à l'exutoire au
moment ``somme(longueurs) / célérité``, et la masse doit être conservée.

Le routage actuel est un réservoir linéaire par tronçon sans translation :
avec le balayage par niveau, l'impulsion traverse toute la chaîne dans la
journée même (retard nul pour K <= 7,5 h, registre R576). Le centre de masse
vaut donc le jour d'injection, pas la somme des temps de parcours. Ce banc doit
ÉCHOUER sur le code actuel, puis passer une fois le chantier 11a posé
(translation rétablie : K = longueur / célérité, débit amont de la veille).
"""
import pytest
import torch

from meandre.routing.graph import RiverGraph
from meandre.routing.message_passing import RoutingLayer
from meandre.routing.withdrawals import WithdrawalData


def _make_chain(n_reaches: int, length_m: float, velocity_mps: float) -> tuple[RiverGraph, torch.Tensor]:
    """Chaîne 0 -> 1 -> ... -> N, un tronçon par arête.

    Retourne le graphe et K (n_nodes,) : temps de parcours du tronçon qui quitte
    chaque nœud, en secondes. Le dernier nœud (exutoire) n'a pas de tronçon aval.
    """
    n_nodes = n_reaches + 1
    src = torch.arange(n_reaches, dtype=torch.long)
    dst = torch.arange(1, n_nodes, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    lengths = torch.full((n_reaches,), length_m)
    travel_days = torch.full((n_reaches,), length_m / velocity_mps / 86400.0)
    edge_attr = torch.stack([lengths, torch.zeros(n_reaches), travel_days], dim=1)
    topo = torch.arange(n_nodes, dtype=torch.long)
    is_lake = torch.zeros(n_nodes, dtype=torch.bool)
    graph = RiverGraph(
        edge_index, edge_attr, topo, is_lake, travel_days.to(torch.long),
    )
    K = torch.zeros(n_nodes)
    K[:n_reaches] = length_m / velocity_mps
    return graph, K


def _run_impulse(graph: RiverGraph, K: torch.Tensor, n_days: int, impulse_day: int = 0,
                 impulse_m3s: float = 1000.0, mode: str = "level",
                 pure_advection: bool = False, n_substeps: int = 2) -> torch.Tensor:
    layer = RoutingLayer(routing_mode=mode, routing_substeps=n_substeps)
    if pure_advection:
        layer.pure_advection = True
    n_nodes = graph.n_nodes
    x = torch.full((n_nodes,), 0.2)
    area = torch.ones(n_nodes)  # km2 local : 1 mm/j sur 1 km2 = 1/86.4 m3/s
    wd = WithdrawalData.zeros(n_days, n_nodes)
    Q_prev = torch.zeros(n_nodes)
    hist: list[torch.Tensor] = []
    for t in range(n_days):
        q_lat = torch.zeros(n_nodes)
        if t == impulse_day:
            q_lat[0] = impulse_m3s * 86.4   # injection de 1000 m3/s pendant 1 j au nœud 0
        Q, _, _ = layer(q_lat, graph, Q_prev, wd, t, K, x,
                        lake_storage=None, area_km2=area,
                        area_km2_local=area)
        Q_prev = Q
        hist.append(Q.clone())
    return torch.stack(hist)  # (n_days, n_nodes)


def test_impulse_arrival_equals_travel_time():
    """Centre de masse = somme(longueurs) / célérité ; masse conservée."""
    n_reaches = 4
    length_m = 86400.0      # 86.4 km
    velocity_mps = 1.0      # 1 m/s -> exactement 1 jour par tronçon
    travel_time = n_reaches * length_m / velocity_mps / 86400.0  # 4 jours
    graph, K = _make_chain(n_reaches, length_m, velocity_mps)
    n_days = int(travel_time) + 10
    Q = _run_impulse(graph, K, n_days, impulse_day=0, pure_advection=True)
    outlet = Q[:, -1]
    total_mass = outlet.sum()
    assert total_mass > 0.0, "l'impulsion n'atteint jamais l'exutoire"
    # Conservation de la masse : tout ce qui est injecté ressort à l'exutoire.
    assert torch.isclose(total_mass, torch.tensor(1000.0), rtol=1e-5), (
        f"masse à l'exutoire {float(total_mass):.3f} m3/s-jour, attendue 1000.0")
    t = torch.arange(n_days, dtype=torch.float64)
    outlet_d = outlet.double()
    centre = float((t * outlet_d).sum() / outlet_d.sum())
    assert abs(centre - travel_time) < 1e-6, (
        f"centre de masse au jour {centre:.3f}, attendu {travel_time:.3f} "
        f"(= somme des longueurs / célérité)")


@pytest.mark.parametrize("mode", ["level", "operator", "operator-lagged"])
def test_impulse_delai_applique_tous_modes(mode: str):
    """Régression 11a : l'impulsion est retardée par la somme des temps de parcours
    (ici 3 jours) dans tous les modes de routage, et la masse est conservée."""
    n_reaches = 3
    length_m = 86400.0      # 86.4 km
    velocity_mps = 1.0      # 1 m/s -> 1 jour par tronçon
    travel_time = n_reaches * length_m / velocity_mps / 86400.0  # 3 jours
    graph, K = _make_chain(n_reaches, length_m, velocity_mps)
    n_days = int(travel_time) + 5
    Q = _run_impulse(graph, K, n_days, impulse_day=1, mode=mode, pure_advection=True)
    outlet = Q[:, -1]
    total_mass = outlet.sum()
    # Rien n'arrive avant le jour de l'injection + temps de parcours.
    assert torch.equal(outlet[: int(1 + travel_time)], torch.zeros(int(1 + travel_time))), (
        f"mode {mode}: arrivée avant le délai de {travel_time:.0f} jours")
    # L'impulsion atteint l'exutoire au jour 1 + travel_time.
    assert torch.equal(outlet[int(1 + travel_time)], torch.tensor(1000.0)), (
        f"mode {mode}: débit jour {1 + travel_time} = {float(outlet[int(1 + travel_time)]):.3f}")
    # Conservation de la masse.
    assert torch.isclose(total_mass, torch.tensor(1000.0), rtol=1e-5), (
        f"mode {mode}: masse à l'exutoire {float(total_mass):.3f} m3/s-jour, attendue 1000.0")
