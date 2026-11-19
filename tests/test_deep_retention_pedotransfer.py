import torch

from meandre.hydrotel.et import calcule_etr
from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.utils import settings
from meandre.vertical.soil_processes import from_toml


def test_declared_profile_reads_pedotransfer_thresholds():
    case = synthetic_case()
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    column = model.vertical_column
    column.declare_soil_profile(from_toml({"process": [
        {"layer": 2, "kind": "lateral", "form": "BASE_LINEAR"},
    ]}))
    coordinates = case["node_coords"]
    territorial = case["territorial"]
    sp = model.spatial_encoder(coordinates, territorial.to_tensor())
    _, legacy, _ = column.params_from_nerf(sp, territorial, coordinates)
    torch.testing.assert_close(legacy["thetacc2"], sp.theta_fc_2)

    fc2 = sp.porosity_2.detach() * 0.7
    wp2 = fc2 * 0.5
    wp3 = sp.theta_fc_3.detach() * 0.5
    column.deep_retention = {
        2: {"theta_fc": fc2, "theta_wp": wp2},
        3: {"theta_wp": wp3},
    }
    _, soil, _ = column.params_from_nerf(sp, territorial, coordinates)
    torch.testing.assert_close(soil["thetacc2"], fc2)
    torch.testing.assert_close(soil["thetapf2"], wp2)
    torch.testing.assert_close(soil["thetapf3"], wp3)
    torch.testing.assert_close(soil["thetacc3"], sp.theta_fc_3)

    original = settings.get("column.root_zone_stress")
    settings.override("column.root_zone_stress", "layered", force=True)
    try:
        _, _, et = column.params_from_nerf(sp, territorial, coordinates)
    finally:
        settings.override("column.root_zone_stress", original, force=True)
    torch.testing.assert_close(et["layered"][0][0], fc2)
    torch.testing.assert_close(et["layered"][0][1], wp2)
    torch.testing.assert_close(et["layered"][1][1], wp3)


def test_deep_thresholds_act_on_transpiration_when_roots_reach_the_layer():
    def transpiration(field_capacity_2):
        t = torch.tensor
        return calcule_etr(
            t([0.20]), t([0.20]), t([0.20]), [t([0.004])],
            [t([0.8])], [t([3.0])], t([0.3]), t([0.1]), t([1.0]),
            0.1, 1.0, 1.0, 1.0, 1.0,
            layered=((field_capacity_2, t([0.1])), (t([0.3]), t([0.1]))),
        )[1]

    field_capacity_2 = torch.tensor([0.30], requires_grad=True)
    result = transpiration(field_capacity_2)
    assert result.item() > 0
    assert transpiration(torch.tensor([0.35])).item() < result.item()
    derivative, = torch.autograd.grad(result.sum(), field_capacity_2)
    assert torch.isfinite(derivative).all() and derivative.item() < 0
