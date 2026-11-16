"""Plafond de percolation sous prior : centre par tronçon, départ au centre, pénalité sur l'écart."""
import numpy as np
import torch

from meandre.priors import soil_priors
from meandre.spatial.field_network import SpatialFieldNetwork


def test_soil_priors_carries_k_sub_only_with_a_center():
    assert "k_sub" not in soil_priors(4)
    pri = soil_priors(4, k_sub_center_m_per_h=np.array([1e-4, 2e-5, 5e-5, 1e-4]))
    assert np.allclose(pri["k_sub"][0], [1e-4, 2e-5, 5e-5, 1e-4])


def test_start_at_center_gives_the_center_then_moves_with_the_field():
    torch.manual_seed(0)
    n = 6
    net = SpatialFieldNetwork(n_territorial=3)
    coords = torch.rand(n, 2) * 5 - 70
    terr = torch.randn(n, 3)
    center = np.linspace(1e-5, 1e-4, n)
    net.adopt_priors(coords, terr, {"k_sub": (center, 0.693)}, preserve=False, start_at_center=("k_sub",))
    sp = net(coords, terr)
    assert np.allclose(sp.k_sub.detach().numpy(), center, rtol=1e-5)
    assert float(net.deviation_prior_loss("level")) < 1e-10
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    net(coords, terr)
    assert float(net.deviation_prior_loss("level")) > 0
