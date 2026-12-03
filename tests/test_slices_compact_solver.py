"""L'élimination directe du sol à tranches résout le même système que torch.linalg.solve, sur des matrices de sous-pas réalistes."""
import torch

from meandre.vertical.deep_slices import solve_small


def test_matches_the_general_solver_on_substep_matrices():
    torch.manual_seed(0)
    n, k = 500, 7
    a = torch.zeros(n, k, k)
    i = torch.arange(k - 1)
    up, down = torch.rand(n, k - 1) * 40, torch.rand(n, k - 1) * 40
    a[:, i, i + 1] = up; a[:, i + 1, i] = down
    a[:, torch.arange(k), torch.arange(k)] = -(torch.cat([up, torch.zeros(n, 1)], 1) + torch.cat([torch.zeros(n, 1), down], 1))
    a[:, 1:, 1:] -= torch.rand(n, 1, 1) * 5 * torch.rand(n, k - 1, k - 1)  # l'epaisseur saturee couple toutes les tranches
    m = torch.eye(k) - (24.0 / 32 / 24.0) * a
    b = torch.randn(n, k) * 0.01
    x, ref = solve_small(m, b), torch.linalg.solve(m.double(), b.double()[:, :, None])[:, :, 0]
    assert float((x - ref).abs().max()) < 1e-6
    assert float((torch.bmm(m, x[:, :, None])[:, :, 0] - b).abs().max()) < 1e-6
