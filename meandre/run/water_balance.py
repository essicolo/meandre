"""Bilan d'eau de la colonne verticale sur une simulation, par tronçon (audit ETL_BILAN=1 du pilote).

Toutes les grandeurs sont des hauteurs d'eau sur l'aire locale du tronçon (mm) : précipitation, ETR, production latérale, évaporation du milieu humide, sublimation, prélèvement souterrain net, et stock (neige, eau du sol, couvert, milieu humide, nappe). Le stock se lit sur l'état à la fin de chaque jour ; les flux du premier jour sont donc exclus, faute d'état au début de ce jour.
"""
import numpy as np

from meandre.vertical.hydrotel_column import SOIL_FRACTION_FLOOR


def _array(x):
    return x.detach().cpu().double().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=np.float64)


def _series(diag, name):
    value = getattr(diag, name, None)
    return None if value is None else _array(value)


def column_water_balance(diag, soil: dict, precipitation) -> dict:
    """Termes du bilan cumulés du deuxième au dernier jour (mm par tronçon) et erreur P − sorties − variation de stock.

    `diag` est le SimDiagnostics de HydroModel.simulate, `soil` le dictionnaire statique du sol de la colonne (z1, z2, z3 en m, fsa la fraction de sol du tronçon), `precipitation` le forçage de précipitation (jours, tronçons) en mm/j."""
    z1, z2, z3 = _array(soil["z1"]), _array(soil["z2"]), _array(soil["z3"])
    # Les teneurs en eau sont par unite de surface de sol, qui n'occupe que la fraction fsa du troncon (le reste est eau libre et impermeable) : la colonne retire du sol e / fsa pour que le troncon perde l'ETR e, et le prelevement souterrain w / fsa sous column.withdrawal_on_reach_area. Sans le facteur fsa, l'erreur contenait -(1 - fsa) fois la variation de l'eau du sol. Le plancher est celui de la colonne : un troncon sans sol (lac) perd par son sol fictif ce que la colonne lui retire sur 1e-3 de son aire.
    soil_water = 1000.0 * np.clip(_array(soil["fsa"]), SOIL_FRACTION_FLOOR, None) * (_series(diag, "theta1") * z1 + _series(diag, "theta2") * z2 + _series(diag, "theta3") * z3)
    stores = {"neige": _series(diag, "swe"), "sol": soil_water, "couvert": _series(diag, "canopy"), "milieu humide": _series(diag, "wet_vol"), "nappe": _series(diag, "s_gw")}
    storage = sum(s for s in stores.values() if s is not None)
    later = slice(1, None)
    terms = {"precipitation": _array(precipitation)[later].sum(0)}
    for label, name in (("ETR", "etr"), ("production", "lateral_mm"), ("evap. milieu humide", "etr_mh"), ("sublimation", "sublimation"), ("prelevement nappe", "gw_withdrawal")):
        series = _series(diag, name)
        terms[label] = np.zeros_like(terms["precipitation"]) if series is None else series[later].sum(0)
    terms["variation de stock"] = storage[-1] - storage[0]
    outputs = sum(terms[k] for k in ("ETR", "production", "evap. milieu humide", "sublimation", "prelevement nappe"))
    terms["erreur"] = terms["precipitation"] - outputs - terms["variation de stock"]
    return terms
