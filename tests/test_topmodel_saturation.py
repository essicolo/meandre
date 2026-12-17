import math

import torch

from meandre.vertical.topmodel_saturation import TopmodelSaturation, TwiDistribution


def _sample(n=200000, scale=1.0):
    """Indice asymétrique à queue exponentielle : 3 plus une loi gamma de forme 2 (queue de taux 1 / scale)."""
    return 3.0 + torch.distributions.Gamma(torch.tensor(2.0, dtype=torch.float64), torch.tensor(1.0 / scale, dtype=torch.float64)).sample((n,))


def _from_sample(t, probs):
    values = torch.quantile(t, torch.tensor(probs, dtype=t.dtype))
    values = torch.cat([t.min()[None], values])
    cdf = torch.cat([torch.zeros(1, dtype=t.dtype), torch.tensor(probs, dtype=t.dtype)])
    return TwiDistribution(values[None, :], cdf[None, :], min_tail_rate=0.55)


def test_tail_extrapolation_gives_the_mean_of_exp():
    """Queue de taux 1 : E[exp(T / 2)] = exp(1,5) (1 - 0,5)^-2, retrouvé à partir de quantiles jusqu'à 0,99."""
    torch.manual_seed(0)
    dist = _from_sample(_sample(), [i / 40 for i in range(1, 40)] + [0.99])
    exact = math.exp(1.5) * 4.0
    assert abs(float(dist.mean_exp(0.5)[0]) / exact - 1.0) < 0.03


def test_fraction_matches_the_sample():
    """Quantiles jusqu'au maximum et E[exp(T / 2)] calculé sur les cellules, comme pour les bassins."""
    torch.manual_seed(0)
    t = _sample(scale=1.5)
    probs = [i / 40 for i in range(1, 40)] + [0.99, 0.999, 1.0]
    dist = _from_sample(t, probs)
    x = torch.exp(t / 2.0)
    sat = TopmodelSaturation(dist, exponent=2.0, mean_x=x.mean()[None])
    for s in (0.2, 0.5, 0.8, 1.0):
        expected = float((s * x / x.mean() >= 1.0).double().mean())
        got = float(sat.fraction(torch.tensor([s], dtype=torch.float64), 1e-6)[0])
        assert abs(got - expected) < 0.01, (s, got, expected)


def test_fraction_rises_with_fill_and_vanishes_when_empty():
    torch.manual_seed(0)
    dist = _from_sample(_sample(), [0.1, 0.5, 0.9, 0.95])
    sat = TopmodelSaturation(dist, exponent=2.0)
    fill = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    f = torch.stack([sat.fraction(v[None], 1e-6)[0] for v in fill])
    assert bool((f[1:] >= f[:-1] - 1e-12).all())
    assert float(f[0]) < 1e-3
    assert 0.0 < float(f[-1]) < 1.0


def test_fraction_has_finite_gradient_in_fill():
    torch.manual_seed(0)
    dist = _from_sample(_sample(), [0.1, 0.5, 0.9, 0.95])
    sat = TopmodelSaturation(dist, exponent=2.0)
    fill = torch.tensor([0.3, 0.7, 0.95], dtype=torch.float64, requires_grad=True)
    sat.twi.values = sat.twi.values.expand(3, -1)
    sat.twi.cdf = sat.twi.cdf.expand(3, -1)
    sat.twi.tail_rate = sat.twi.tail_rate.expand(3)
    sat.log_mean_x = sat.log_mean_x.expand(3)
    sat.fraction(fill, 1e-6).sum().backward()
    assert bool(torch.isfinite(fill.grad).all()) and bool((fill.grad > 0).all())
