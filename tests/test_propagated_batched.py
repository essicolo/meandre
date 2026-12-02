"""Les jacobiennes du gradient propagé en une rétropropagation vectorisée égalent celles de la boucle par état."""
import torch

from meandre.training.equilibrium_gradient import node_jacobians
from meandre.utils import settings


def _cycle(n=7, m=4, P=3, steps=20):
    torch.manual_seed(0)
    w = torch.randn(P, requires_grad=True)
    params = torch.tanh(torch.randn(n, P) * w)  # sorties intermédiaires reliées à des poids
    starts = [torch.rand(n, requires_grad=True) for _ in range(m)]
    x = list(starts)
    for _ in range(steps):
        x = [0.9 * x[j] + 0.05 * torch.sin(x[(j + 1) % m]) + 0.01 * params[:, j % P] * x[j] ** 2 for j in range(m)]
    passing_state = starts[0]
    ends = [passing_state] + x[1:]
    return ends, starts, params


def test_batched_jacobians_equal_loop():
    ends, starts, params = _cycle()
    A0, B0, p0 = node_jacobians(ends, starts, params, retain_graph=True)
    A1, B1, p1 = node_jacobians(ends, starts, params, retain_graph=True, batched=True)
    assert p0 == p1
    assert torch.allclose(A0, A1, rtol=1e-6, atol=1e-7)
    assert torch.allclose(B0, B1, rtol=1e-6, atol=1e-7)


def test_batched_setting_is_declared_and_off_by_default():
    assert settings.SCHEMA["trainer.propagated_state_gradient_batched"].default is False
