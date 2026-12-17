"""Réglages posés que la configuration active ne lit pas (audit du 2026-12-01, défaut 12).

Une recette est le document qui définit le modèle. Sous le sol à tranches et sans nappe libre, plusieurs réglages qu'elle portait ne sont lus par aucun module : un lecteur y lisait l'équilibre hydrostatique et Dupuit par couche, le code calculait autre chose. `inert_settings` dresse la liste de ces réglages ; la colonne l'imprime une fois au démarrage.
"""
from __future__ import annotations

from meandre.utils import settings

# Lus par la seule nappe libre (groundwater.water_table) : enable_free_water_table, le débit de Dupuit-Boussinesq et l'extraction par la zone saturée.
WATER_TABLE_ONLY = ("groundwater.specific_yield", "groundwater.conductance", "groundwater.exponent", "groundwater.river_depth_m", "groundwater.reference_head_m", "groundwater.extinction_depth_m", "groundwater.extraction_fraction", "groundwater.water_table_coupling", "groundwater.extraction_capped_by_demand", "groundwater.dupuit_boussinesq")


def _on(key: str) -> bool:
    value = settings.get(key)
    return value is True or value == "1"


def inert_settings(profile=None) -> list[str]:
    """Phrases, une par réglage posé sans effet dans la configuration active ; `profile` est le profil de sol déclaré de la colonne."""
    messages = []
    slices = int(settings.get("column.deep_slices") or 0)
    water_table = _on("groundwater.water_table")
    if slices:
        if settings.get("column.lateral_transmissivity") == "hydrostatic":
            messages.append("column.lateral_transmissivity = hydrostatic : sous column.deep_slices, chaque tranche a son propre écoulement latéral ; les tables d'équilibre hydrostatique des couches 2 et 3 sont calculées et jamais lues")
        if profile is not None and any(p.layer == 2 and p.kind == "lateral" for p in profile.processes):
            messages.append("processus latéral déclaré sur la couche 2 : sous column.deep_slices, seul le facteur de l'écoulement latéral de la couche 3 est lu")
        if _on("groundwater.free_recession"):
            messages.append("groundwater.free_recession : krec n'est lu par aucun processus sous column.deep_slices")
        if settings.get("groundwater.rock_table") and not water_table and not settings.get("groundwater.fractured_rock"):
            messages.append("groundwater.rock_table : sous column.deep_slices la base du profil est fermée ; la conductivité du roc n'est lue que par la nappe libre ou le roc fracturé, éteints")
    if not water_table:
        for key in WATER_TABLE_ONLY:
            if settings.is_posed(key):
                messages.append(f"{key} : lu par la seule nappe libre (groundwater.water_table), éteinte")
    return messages
