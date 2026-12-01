"""Clone FIDÈLE du milieu humide isolé d'Hydrotel (réservoir type SWAT), porté
ligne-à-ligne du C++ (bv3c2.cpp:1460 CalculMilieuHumideIsole, init
milieu_humide_isole.cpp:34), vectorisé, différentiable. Sous-projet PROPRE.

Le milieu humide isolé intercepte la production du sol sur sa fraction de
drainage, la stocke dans un réservoir dont la surface dépend du volume
(wetsa = B·vol^A), perd de l'eau par évaporation et infiltration (seepage), et
relâche le surplus au-dessus du volume normal (wetnvol) avec une constante de
temps c_prod, ou déborde au-dessus du volume max (wetmxvol). La sortie
(débordement + seepage) retourne à la production de l'UHRH.

A et B sont dérivés de la géométrie (init) :
  wetmxsa = wet_a·1e6 ; wetmxvol = wetdmax·wetmxsa
  wet_nsa = frac·wetmxsa ; wetnvol = wetdnor·wet_nsa
  A = (log10(wetmxsa)-log10(wet_nsa)) / (log10(wetmxvol)-log10(wetnvol))
  B = wetmxsa / wetmxvol^A
"""
from __future__ import annotations
import math
import torch
from torch import Tensor


def init_wetland_geom(wet_a_km2, wetdmax, frac, wetdnor):
    """Dérive (A, B, wetnvol, wetmxvol) de la géométrie (milieu_humide_isole.cpp:56-63).
    wet_a_km2 = superficie du milieu humide [km2]."""
    wetmxsa = wet_a_km2 * 1.0e6              # m2
    wetmxvol = wetdmax * wetmxsa            # m3
    wet_nsa = frac * wetmxsa                # m2
    wetnvol = wetdnor * wet_nsa            # m3
    A = (math.log10(wetmxsa) - math.log10(wet_nsa)) / (math.log10(wetmxvol) - math.log10(wetnvol))
    B = wetmxsa / wetmxvol ** A
    return A, B, wetnvol, wetmxvol


def wetland_geom_vec(wet_a_km2, wetdmax, frac, wetdnor):
    """Version VECTORISÉE (tenseurs par nœud) de init_wetland_geom, différentiable.
    Suppose wet_a_km2 > 0 partout (les nœuds sans milieu humide doivent passer une
    valeur factice positive et être masqués en aval — sinon log10(0)=−inf → NaN)."""
    wetmxsa = wet_a_km2 * 1.0e6
    wetmxvol = wetdmax * wetmxsa
    wet_nsa = frac * wetmxsa
    wetnvol = wetdnor * wet_nsa
    A = (torch.log10(wetmxsa) - torch.log10(wet_nsa)) / (torch.log10(wetmxvol) - torch.log10(wetnvol))
    B = wetmxsa / wetmxvol.pow(A)
    return A, B, wetnvol, wetmxvol


def capped_wetland_demand(demand_mm, soil_etr_mm, c_ev):
    """Demande passee au reservoir du milieu humide quand son evaporation est plafonnee par ce que le sol de la meme
    surface n'a pas evapore (column.wetland_evaporation_capped_by_demand) : le reservoir evapore c_ev x demande, donc
    la demande rendue vaut min(demande, (demande - ETR du sol)+ / c_ev), et sol plus reservoir ne depassent pas la demande."""
    c = torch.clamp(torch.as_tensor(c_ev, dtype=demand_mm.dtype, device=demand_mm.device), min=1e-6)
    return torch.minimum(demand_mm, torch.clamp(demand_mm - soil_etr_mm, min=0.0) / c)


def calcul_milieu_humide_isole(wet_vol, apport_mm, evp_mm, prod_mm, hru_ha, wet_fr,
                               A, B, wetnvol, wetmxvol, wet_k, c_ev, c_prod, pdt=24, seepage_capacity_m3=None):
    """Un pas de temps (bv3c2.cpp:1460). wet_vol [m3] = volume au DÉBUT du pas.
    apport_mm = apport (neige) DÉJÀ ×wetfr ; evp_mm = ETP totale ; prod_mm =
    production sol (surf+hypo+base) ; hru_ha = aire UHRH [ha] ; wet_fr = fraction
    drainée (wetdrafr) ; wet_k = ksat_bs [mm/h] ; pdt = pas [h].
    Retourne (wet_vol_new, wetsep, wetflwi, wetflwo, wetprod_mm, wetev).
    wetev [m3] est une perte ATMOSPHERIQUE reelle : elle n'etait pas retournee, donc
    jamais declaree au bilan, et un audit de fermeture la lisait comme une fuite
    (2026-08-20). La physique est inchangee, seul le diagnostic l'ignorait.
    Sous wetland.seepage_destination = soil, l'infiltration wetsep [m3] n'entre plus dans wetprod_mm : l'appelant la verse au sol,
    et seepage_capacity_m3 (espace poreux libre sous le milieu humide) la plafonne ; le reste demeure dans le reservoir."""
    from meandre.utils import settings as _settings
    _destination = _settings.get("wetland.seepage_destination")
    if _destination not in ("reach", "soil"):
        raise ValueError(f"wetland.seepage_destination inconnu : {_destination!r} (reach ou soil)")
    wetsa = B * wet_vol.pow(A) / 10000.0                  # surface [ha]
    wetev = 10.0 * c_ev * evp_mm * wetsa
    wetsep = wet_k * wetsa * (pdt * 10.0)
    if _destination == "soil" and seepage_capacity_m3 is not None:
        wetsep = torch.minimum(wetsep, torch.clamp(seepage_capacity_m3, min=0.0))
    _seep_share = 0.0 if _destination == "soil" else 1.0
    # COUPLAGE CONSERVATIF (decision d'Essi, 2026-08-20). Le reservoir recoit EXACTEMENT ce que
    # le troncon lui retire (prod x wet_fr), et la precipitation directe sur sa surface
    # disparait : le sol a deja traite cette eau sur tout le troncon, la recrediter la compte deux
    # fois. La formulation d'Hydrotel retire prod x wet_fr mais ne credite que
    # prod x (wet_fr - wetsa/hru), et compense par la precipitation directe : la difference
    # (apport - prod) x wetsa/hru est creee ou detruite, et vaut 1.38 % de la precipitation sur
    # OUTV. Ici le bilan ferme (+0.01 %), les seules pertes etant l'evaporation (atmospherique)
    # et le stock.
    wetflwi = prod_mm * 10.0 * hru_ha * wet_fr

    wet_vol = wet_vol - wetsep - wetev + wetflwi

    # ajustement si volume négligeable (l.1487-1497)
    low = wet_vol < 0.001
    wetsep = torch.where(low, wetsep + wet_vol, wetsep)
    wet_vol = torch.where(low, torch.zeros_like(wet_vol), wet_vol)
    negsep = low & (wetsep < 0.0)
    wetev = torch.where(negsep, wetev + wetsep, wetev)
    wetsep = torch.where(negsep, torch.zeros_like(wetsep), wetsep)

    # SORTIE CONTINUE (wetland.outflow_law = continuous, 2026-11-25) : surverse de ce qui depasse le volume maximal, puis drainage
    # du reste au-dessus du niveau normal sur c_prod ; continue et croissante en volume, la loi du C++ chutant au passage du maximum.
    if _settings.get("wetland.outflow_law") == "continuous":
        overflow = torch.clamp(wet_vol - wetmxvol, min=0.0)
        kept = wet_vol - overflow
        drainage = torch.clamp(kept - wetnvol, min=0.0) / c_prod
        wetflwo = overflow + drainage
        wet_vol = kept - drainage
        wetprod_mm = wetflwo / (hru_ha * 10.0) + _seep_share * wetsep / (hru_ha * 10.0)
        return wet_vol, wetsep, wetflwi, wetflwo, wetprod_mm, wetev
    # débordement / relâche (l.1502-1514)
    above = wet_vol > wetnvol
    under_max = wet_vol <= wetmxvol
    flwo_norm = (wet_vol - wetnvol) / c_prod
    flwo_over = wet_vol - wetmxvol
    wetflwo = torch.where(above, torch.where(under_max, flwo_norm, flwo_over),
                          torch.zeros_like(wet_vol))
    wet_vol = torch.where(above, torch.where(under_max, wet_vol - flwo_norm,
                                             torch.full_like(wet_vol, float('nan'))), wet_vol)
    # cas débordement : wet_vol = wetmxvol
    wet_vol = torch.where(above & ~under_max, torch.as_tensor(wetmxvol, dtype=wet_vol.dtype), wet_vol)

    wetprod_mm = wetflwo / (hru_ha * 10.0) + _seep_share * wetsep / (hru_ha * 10.0)
    return wet_vol, wetsep, wetflwi, wetflwo, wetprod_mm, wetev
