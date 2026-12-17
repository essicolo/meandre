"""Profondeur du lit apprise par tronçon (`column.river_bed_learned`) : neutre sans le réglage, et gradient du débit égal à une différence finie."""
from dataclasses import fields

from tests import column_balance_case as c
import pytest
import torch

from meandre.model import HydroModel
from meandre.routing.graph import synthetic_linear_graph
from meandre.routing.withdrawals import WithdrawalData
from meandre.spatial.field_network import SpatialParams
from meandre.spatial.territorial import TerritorialFeatures
from meandre.utils import settings
from meandre.utils.state import HydroState
from meandre.vertical import soil_processes

N, DAYS = 6, 25
REACHES = [dict(bedrock_m=6.0 + i, hand_m=8.0 + i, slope=0.02, hillslope_m=250.0, theta_r=0.065, area_physical_km2=5.0 + i) for i in range(N)]
INDEX = [f.name for f in fields(SpatialParams)].index("river_bed_factor")


def build(tmp_path, learned):
    doc = c.configure(tmp_path, off={"column.river_bed_learned": learned, "column.interlayer_conductivity": "geometric", "column.n_substeps": 32, "column.compile_slices": False}, reaches=REACHES)
    rs = c._reaches(REACHES)
    col = lambda k: torch.tensor([float(r[k]) for r in rs])
    torch.manual_seed(0)
    model = HydroModel(n_nodes=N, n_forcing=6, use_temperature=False, column_mode="hydrotel", use_frost_rankinen=True, soil_frozen_gate=True, soil_clone_substep=int(doc["column"]["n_substeps"]))
    column, full = model.vertical_column, lambda x: torch.full((N,), float(x))
    column.set_land_cover({"f_water_raw": col("f_water"), "f_urban_raw": col("f_urban"), "f_forest_raw": col("f_forest"), "f_agriculture_raw": col("f_agriculture"), "wet_a_raw": col("wetland_km2"), "wet_dra_fr_raw": full(0.3), "frac_raw": full(0.8), "wetdnor_raw": full(0.2), "wetdmax_raw": full(0.3), "ksat_bs_raw": full(0.5), "c_ev_raw": full(0.6), "c_prod_raw": full(10.0)})
    column.set_vg_residual(col("theta_r"), col("theta_r"))
    column.soil_profile = soil_processes.from_toml(doc["soil"])
    terr = TerritorialFeatures.zeros(n_nodes=N, n_features=17)
    terr.physical.update(area_km2_physical=col("area_physical_km2"), area_km2_local=col("area_local_km2"), slope_fraction=col("slope"), hillslope_length_m=col("hillslope_m"), wet_vol_init_raw=col("wetland_km2") * 0.0)
    kw = dict(forcing=c.default_forcing(DAYS, N, start_day=150), initial_state=HydroState.zeros(N), graph=synthetic_linear_graph(N, tau_days=1), node_coords=c._coords(N, rs), territorial=terr, withdrawals=WithdrawalData(net=torch.zeros(DAYS, N), net_gw=torch.zeros(DAYS, N)), day_of_year=(torch.arange(DAYS) + 150) % 365 + 1)
    return model, kw


@pytest.fixture(autouse=True)
def _restore():
    yield
    settings.override("column.river_bed_learned", False, force=True)


def test_the_output_is_unread_without_the_setting(tmp_path):
    model, kw = build(tmp_path, False)
    with torch.no_grad():
        before = model.simulate(**kw)[0]
        model.spatial_encoder.fc_out.bias[INDEX] += 2.0
        assert torch.equal(before, model.simulate(**kw)[0])


def test_gradient_matches_finite_difference(tmp_path):
    model, kw = build(tmp_path, True)
    b = model.spatial_encoder.fc_out.bias
    model.simulate(**kw)[0].sum().backward()
    g = float(b.grad[INDEX])
    with torch.no_grad():
        v = []
        for eps in (0.05, -0.05):
            b[INDEX] += eps
            v.append(float(model.simulate(**kw)[0].double().sum()))
            b[INDEX] -= eps
    fd = (v[0] - v[1]) / 0.1
    print("gradient", g, "difference finie", fd)
    assert abs(fd) > 1e-3 and abs(g - fd) < 0.15 * abs(fd)


def test_a_steeper_output_moves_faster_and_keeps_its_centre(tmp_path):
    """Même centre, pente multipliée : la sortie brute nulle rend toujours 0,1, et un même écart brut change davantage le facteur."""
    encoder = build(tmp_path, True)[0].spatial_encoder
    raw = torch.zeros(3, SpatialParams.N_PARAMS)
    raw[1, INDEX], raw[2, INDEX] = 0.2, -0.2
    out = {}
    for scale in (1.0, 5.0):
        settings.override("field_constraints.river_bed_slope", scale, force=True)
        out[scale] = encoder._apply_constraints(raw).river_bed_factor
    settings.override("field_constraints.river_bed_slope", 1.0, force=True)
    assert torch.allclose(out[1.0][0], torch.tensor(0.1), atol=1e-4) and torch.allclose(out[5.0][0], torch.tensor(0.1), atol=1e-4)
    assert float((out[5.0][1] / out[5.0][0]).log() / (out[1.0][1] / out[1.0][0]).log()) > 3.0


def test_a_warm_start_keeps_its_bed_factor_when_the_slope_changes(tmp_path):
    """Départ à chaud sous une pente nouvelle (`field_constraints.river_bed_slope_from`) : la sortie brute est remise à l'échelle au chargement, si bien que le facteur du lit de départ ne change pas et que les autres sorties ne bougent pas."""
    model, kw = build(tmp_path, True)
    encoder = model.spatial_encoder
    with torch.no_grad():
        encoder.fc_out.bias[INDEX] += 0.3
        encoder.fc_out.weight[INDEX] += 0.05
    coords, terr = kw["node_coords"], kw["territorial"].to_tensor()
    try:
        before = encoder(coords, terr)
        settings.override("field_constraints.river_bed_slope", 5.0, force=True)
        settings.override("field_constraints.river_bed_slope_from", 1.0, force=True)
        model.keep_start_under_new_slopes()
        after = encoder(coords, terr)
    finally:
        settings.override("field_constraints.river_bed_slope", 1.0, force=True)
        settings.override("field_constraints.river_bed_slope_from", 0.0, force=True)
    assert float(before.river_bed_factor.std()) > 1e-3
    assert torch.allclose(before.river_bed_factor, after.river_bed_factor, rtol=1e-5)
    assert torch.equal(before.K_sat_1, after.K_sat_1)
