"""Parcours des blocs à rebours : son gradient égale celui de la série entière, là où des blocs isolés s'en écartent."""
import dataclasses

import pytest
import torch

from meandre.training.reverse_adjoint import ReverseAdjoint
from meandre.utils import settings
from tests.test_river_bed_learned import build

FIELDS = ["theta1", "theta2", "theta3", "S_gw", "slices"]
BLOCK, N_BLOCKS = 6, 4


@pytest.fixture(autouse=True)
def _restore():
    yield
    settings.override("column.river_bed_learned", False, force=True)


def piece(kw, a, b):
    out = dict(kw, forcing=kw["forcing"][a:b], withdrawals=kw["withdrawals"].slice(a, b), day_of_year=kw["day_of_year"][a:b])
    out.pop("initial_state")
    return out


def gradient(model):
    g = torch.cat([p.grad.flatten() for n, p in model.named_parameters() if n.startswith("spatial_encoder") and p.grad is not None]).clone()
    model.zero_grad()
    return g


def test_reverse_blocks_match_the_whole_series(tmp_path):
    model, kw = build(tmp_path, True)
    total = BLOCK * N_BLOCKS
    weights = torch.linspace(0.2, 2.0, total)[:, None]  # une perte qui pese davantage la fin : l'effet differe compte
    loss = lambda q, a: (weights[a:a + q.shape[0]] * q).sum()

    start = kw["initial_state"]
    q, _ = model.simulate(initial_state=start, **piece(kw, 0, total))[:2]
    loss(q, 0).backward()
    whole = gradient(model)

    photos, state = [], start
    with torch.no_grad():
        for k in range(N_BLOCKS):
            photos.append((state, model._snapshot_attributes()))
            _, state = model.simulate(initial_state=state, continue_state=k > 0, **piece(kw, k * BLOCK, (k + 1) * BLOCK))[:2]
            state = state.detach()

    def blocks(adjoint):
        for k in reversed(range(N_BLOCKS)):
            s, photo = photos[k]
            model._restore_attributes(photo)
            s = adjoint.begin_block(model, s) if adjoint else s
            q, end = model.simulate(initial_state=s, continue_state=k > 0, **piece(kw, k * BLOCK, (k + 1) * BLOCK))[:2]
            value = loss(q, k * BLOCK)
            if adjoint:
                value = value + adjoint.future_loss(end)
            value.backward()
            if adjoint:
                adjoint.collect()
        return gradient(model)

    isolated, reverse = blocks(None), blocks(ReverseAdjoint(FIELDS))
    err = lambda g: float((g - whole).norm() / whole.norm())
    cos = lambda g: float(torch.dot(g, whole) / (g.norm() * whole.norm()))
    print(f"ecart relatif au gradient de la serie : blocs isoles {err(isolated):.3f} (cosinus {cos(isolated):.3f}), a rebours {err(reverse):.3f} (cosinus {cos(reverse):.4f})")
    assert err(reverse) < 0.05 and err(reverse) < 0.5 * err(isolated)
