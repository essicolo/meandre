"""Quelles sorties du champ spatial chaque configuration lit-elle.

Écrit le 2026-11-17, après avoir mesuré que douze des trente sorties du champ du modèle provincial
ne recevaient rien du débit : chaque remplacement d'une pièce de la physique avait laissé sa sortie
dans le champ, apprise par personne, exportée comme une carte et parfois ancrée sur la littérature.
La liste des sorties non lues est ici fixée pour quelques configurations, sur un petit domaine
fabriqué. Un changement du code qui débranche ou rebranche une sortie casse ce test : la liste se met
alors à jour en connaissance de cause, au lieu de dériver en silence.
"""
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import flow_gradient_by_output, synthetic_case, unread_outputs
from meandre.vertical import soil_processes

# Jamais lues dans ces configurations : capacité au champ et points de flétrissement sans processus
# à seuil qui les nomme, Manning (diagnostic de hauteur d'eau seulement), température de l'eau
# éteinte, réservoir souterrain et courbe de van Genuchten non employés, retard de fonte sous couvert
# sans son option ; exposant de l'aire contributive par tronçon sans column.saturated_area_exponent_from_field ; alpha et n de van Genuchten appris sans column.vg_direct.
NEVER_READ = {"theta_fc_2", "theta_wp_2", "theta_wp_3", "manning_n", "k_gw", "T_gw", "K_atm", "vg_n", "dT_canopee_feu", "dT_canopee_conif", "vsa_exponent", "bedrock_depth_factor", "conductivity_decay_length", "rock_layer_thickness", "vg_alpha_1", "vg_n_1", "vg_alpha_deep", "vg_n_deep", "river_bed_factor"}
DARCY_OUTPUTS = {"k_vert_3", "k_lat_3", "c_conn_3"}
# Facteur de la loi de versant sature (BASE_HILLSLOPE_SATURATED, 2026-11-19), lu seulement quand elle est declaree.
HILLSLOPE_OUTPUTS = {"hillslope_factor", "K_aquifer"}

PROVINCIAL_PROFILE = {"layers": 3, "process": [
    {"layer": 2, "kind": "lateral", "form": "BASE_LINEAR"},
    {"layer": 3, "kind": "lateral", "form": "BASE_THRESH_POWER", "tau_days": 3.0, "exponent": 2.0, "scale_mm": 5.0},
    {"layer": 3, "kind": "percolation", "form": "PERC_THRESH_POWER", "tau_days": 2.0, "ceiling_mm_per_day": 2.0}]}
LEARNED_CEILING_PROFILE = {"layers": 3, "process": [
    {"layer": 2, "kind": "lateral", "form": "BASE_LINEAR"},
    {"layer": 3, "kind": "lateral", "form": "BASE_THRESH_POWER", "tau_days": 3.0},
    {"layer": 3, "kind": "percolation", "form": "PERC_THRESH_POWER", "tau_days": 2.0, "ceiling_mm_per_day": "k_sub"}]}
DARCY_PROFILE = {"layers": 3, "process": [
    {"layer": 2, "kind": "lateral", "form": "BASE_LINEAR"},
    {"layer": 3, "kind": "lateral", "form": "BASE_SLOPE_POWER", "k": "k_lat_3", "exponent": "c_conn_3", "saturation": "field_capacity"},
    {"layer": 3, "kind": "percolation", "form": "PERC_POWER_LAW", "k": "k_vert_3", "exponent": "c_conn_3", "saturation": "field_capacity"}]}

CASES = {
    "sans profil, fonte uniforme": (False, None, NEVER_READ | DARCY_OUTPUTS | HILLSLOPE_OUTPUTS | {"theta_fc_3", "C_f", "T_melt", "k_sub"}),
    "profil provincial": (True, PROVINCIAL_PROFILE, NEVER_READ | DARCY_OUTPUTS | HILLSLOPE_OUTPUTS | {"K_sat_3", "krec", "k_sub"}),
    "plafond appris": (True, LEARNED_CEILING_PROFILE, NEVER_READ | DARCY_OUTPUTS | HILLSLOPE_OUTPUTS | {"K_sat_3", "krec"}),
    "couche 3 par Darcy": (True, DARCY_PROFILE, NEVER_READ | HILLSLOPE_OUTPUTS | {"krec", "k_sub"}),
}


@pytest.mark.parametrize("label", list(CASES))
def test_unread_outputs_are_the_expected_ones(label):
    spatial_melt, profile, expected = CASES[label]
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, spatial_melt=spatial_melt)
    if profile is not None:
        model.vertical_column.soil_profile = soil_processes.from_toml(profile)
    unread = set(unread_outputs(model, **synthetic_case()))
    assert unread == expected, f"{label} : sorties debranchees en trop {sorted(unread - expected)}, rebranchees {sorted(expected - unread)}"


def test_probe_leaves_the_model_clean():
    """La sonde rend le champ comme elle l'a trouvé : ni capture en cours, ni gradient restant."""
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6)
    gradients = flow_gradient_by_output(model, **synthetic_case())
    assert len(gradients) == model.spatial_encoder.fc_out.out_features
    assert not getattr(model.spatial_encoder, "capture_raw", False)
    assert model.spatial_encoder.raw_capture == []
    assert all(parameter.grad is None for parameter in model.parameters())


# Sol a six tranches (column.deep_slices, audit du 2026-12-01) : K_sat_2 n'est lu par aucun calcul, les tranches portant les
# parametres de la couche 3 ; porosity_2 (et theta_fc_2, qui fixe la courbe de la couche 2) ne sont lues que par le stress hydrique de la couche 2 fictive et la teneur de depart, et
# column.slices_single_porosity les rend a porosity_3. Courbe de van Genuchten tiree de la capacite au champ (sans vg_direct), stress matriciel.
SLICES_UNREAD = {"K_aquifer", "K_atm", "K_sat_2", "T_gw", "bedrock_depth_factor", "c_conn_3", "conductivity_decay_length", "dT_canopee_conif", "dT_canopee_feu", "k_gw", "k_lat_3", "k_sub", "k_vert_3", "krec", "manning_n", "rock_layer_thickness", "theta_wp_1", "theta_wp_2", "theta_wp_3", "vg_alpha_1", "vg_alpha_deep", "vg_n_1", "vg_n_deep", "vsa_exponent", "river_bed_factor"}


@pytest.mark.parametrize("single_porosity", [False, True])
def test_unread_outputs_under_slices(monkeypatch, single_porosity):
    from meandre.utils import settings

    values = {"column.deep_slices": 6, "column.retention": "van_genuchten", "column.water_stress": "matric", "column.interlayer_conductivity": "harmonic", "column.slices_saturation_scheme": "newton", "column.slices_single_porosity": single_porosity}
    original = settings.get
    monkeypatch.setattr(settings, "get", lambda key, *a, **k: values[key] if key in values else original(key, *a, **k))
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, spatial_melt=True, column_mode="hydrotel")
    model.vertical_column.soil_profile = soil_processes.from_toml({"layers": 3, "process": [{"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": "hillslope_factor"}]})
    case = synthetic_case()
    case["territorial"].physical["hillslope_length_m"] = torch.full((6,), 241.0)
    unread = set(unread_outputs(model, **case))
    expected = SLICES_UNREAD | ({"porosity_2", "theta_fc_2"} if single_porosity else set())
    assert unread == expected, f"sorties debranchees en trop {sorted(unread - expected)}, rebranchees {sorted(expected - unread)}"
