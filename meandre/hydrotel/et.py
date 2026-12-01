"""Clone FIDÈLE de la chaîne évapotranspiration d'Hydrotel, porté ligne-à-ligne
du C++ vers PyTorch, vectorisé, différentiable. Sous-projet PROPRE.

ETR réelle par couche (bv3c2.cpp:2211 CalculeEtr) : évaporation sol nu
     (esnu, couche 1, atténuée par l'indice foliaire via Beer-Lambert) +
     transpiration (tp, répartie entre couches par racine × humidité). Boucle
     sur les classes d'occupation perméables (_index_autres = hors eau/imperm).

Constantes : BETA=1.1 (constantes.hpp:48). Params sol (thetacc/thetapf/alpha)
de proprietehydrolique.sol ; des/coef_assech/krec de bv3c.csv.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor

BETA = 1.1   # constantes.hpp:48


def _stress(ftheta: Tensor, alpha: Tensor) -> Tensor:
    """kas/kat (bv3c2.cpp:2266) : (1-e^{-α·f}) / (1 - 2e^{-α} + e^{-α·f})."""
    ea = torch.exp(-alpha)
    eaf = torch.exp(-alpha * ftheta)
    return (1.0 - eaf) / (1.0 - 2.0 * ea + eaf)


def log_suction_vg(theta: Tensor, thetas: Tensor, n: Tensor, theta_r: Tensor, alpha: Tensor) -> Tensor:
    """Logarithme de la succion de van Genuchten (psi en m, positive) : ln psi = ln(Se^(-1/m) - 1) / n - ln alpha.

    Calcul en logarithme, ln(e^x - 1) = x + ln(1 - e^(-x)) avec x = -ln(Se) / m, pour rester fini quand Se est petit et n proche de 1 (Se^(-1/m) dépasse le plus grand flottant à 32 bits dès Se = 1e-3 pour n = 1,09). Les bornes de Se ne sont que numériques : au plus petit flottant positif la succion est telle que le stress vaut déjà zéro à la précision machine, et VG_SE_MAX est celle de `vg_psi`."""
    from meandre.hydrotel.bv3c2 import VG_SE_MAX
    m = 1.0 - 1.0 / n
    se = torch.clamp((theta - theta_r) / torch.clamp(thetas - theta_r, min=1e-6), min=torch.finfo(theta.dtype).tiny, max=VG_SE_MAX)
    x = -torch.log(se) / m
    return (x + torch.log(-torch.expm1(-x))) / n - torch.log(alpha)


def matric_stress(log_psi: Tensor, psi50, shape) -> Tensor:
    """Facteur de prélèvement racinaire de van Genuchten (1987), loi continue en S : 1 / (1 + (psi / psi50)^p), écrit sigmoid(-p (ln psi - ln psi50)). psi50 en m de succion, p sans dimension."""
    return torch.sigmoid(-float(shape) * (log_psi - math.log(float(psi50))))


def _potential_transpiration(etp, evapo, esnu, ratio, capped_by_demand):
    """Transpiration potentielle du couvert (m) : (ETP − evapo) × (BETA + (1 − BETA) × ratio) (bv3c2.cpp:2290), bornée par ETP − esnu sous capped_by_demand."""
    tp = (etp - evapo) * (BETA + (1.0 - BETA) * ratio)
    if capped_by_demand:
        tp = torch.minimum(tp, torch.clamp(etp - esnu, min=0.0))
    return tp


def root_fractions(tops: Tensor, bottoms: Tensor, root_depth: Tensor, beta_per_cm: float) -> Tensor:
    """Part de la masse racinaire dans chaque compartiment [haut, bas] (m, (M, K), haut 0 à la surface), distribution de Jackson et al. (1996) Y(d) = 1 − beta^d, d en cm, tronquée à la profondeur racinaire D (m, (M,)) et au bas du dernier compartiment, puis renormalisée : la somme vaut 1."""
    depth = torch.minimum(root_depth, bottoms[:, -1])
    depth = torch.clamp(depth, min=1e-6)
    log_beta = math.log(float(beta_per_cm))
    cumul = lambda d: -torch.expm1(100.0 * log_beta * torch.minimum(d, depth[:, None]))
    total = -torch.expm1(100.0 * log_beta * depth)
    return (cumul(bottoms) - cumul(tops)) / total[:, None]


def root_zone_uptake(log_psi: Tensor, tops: Tensor, bottoms: Tensor, etp_classes, root_depth, leaf_index, des, coef_assech, psi50, shape, compensation, beta_per_cm, capped_by_demand=False) -> Tensor:
    """ETR par compartiment (m, (M, K)), le compartiment 0 étant la couche 1 et les suivants les tranches du sol profond (column.root_uptake = root_zone, 2026-12-01).

    Chaque classe de couvert prélève sur sa seule zone racinaire, de la surface à sa profondeur racinaire, selon la distribution de Jackson et al. (1996) (`root_fractions`) ; un compartiment sous cette profondeur ne cède rien aux racines, son eau ne remonte que par l'écoulement entre tranches (remontée capillaire de Darcy). Le facteur de stress de chaque compartiment est la loi en S de van Genuchten (1987), a_k = 1 / (1 + (psi_k / psi50)^p), sur la succion log_psi du compartiment (ln m), celle de la loi que ce compartiment emploie réellement ; une succion nulle ou négative (eau sous pression) donne a_k = 1, sans réduction par manque d'oxygène. Indice omega = somme r_k a_k et compensation de Jarvis (1989), transpiration = coef_assech × demande × omega / (omega_c + (1 − omega_c) omega), répartie au prorata de r_k a_k. Évaporation du sol nu sur la couche 1 comme dans `calcule_etr`. Les demandes de classe sont déjà pondérées par leur part du tronçon : les sorties sont des hauteurs du tronçon."""
    stress = matric_stress(log_psi, psi50, shape)
    wc = float(compensation)
    etr = torch.zeros_like(log_psi)
    for etp, z, lai in zip(etp_classes, root_depth, leaf_index):
        pos = etp > 0.0
        evapo = etp * torch.exp(-des * lai)
        esnu = (coef_assech * stress[:, 0]) * evapo
        zt = z if torch.is_tensor(z) else torch.full_like(etp, float(z))
        weights = root_fractions(tops, bottoms, zt, beta_per_cm) * stress
        omega = weights.sum(1)
        kat = omega / (wc + (1.0 - wc) * omega)
        ratio = torch.where(evapo > 0.0, esnu / torch.clamp(evapo, min=1e-12), torch.zeros_like(evapo))
        tp = (coef_assech * kat) * _potential_transpiration(etp, evapo, esnu, ratio, capped_by_demand)
        share = weights / torch.clamp(omega, min=1e-12)[:, None]
        day = tp[:, None] * share
        day = torch.cat([day[:, :1] + esnu[:, None], day[:, 1:]], dim=1)
        etr = etr + torch.where(pos[:, None], day, torch.zeros_like(day))
    return etr


def calcule_etr(theta1, theta2, theta3, etp_classes, root_depth, leaf_index,
                thetacc, thetapf, alpha, z11, z22, z33, des, coef_assech, layered=None, matric=None, capped_by_demand=False):
    """CalculeEtr (bv3c2.cpp:2211), un pas de temps, sommé sur les classes
    perméables. Tout vectorisé sur les nœuds ; les listes par classe sont des
    listes Python (peu de classes).

    etp_classes : liste de tenseurs ETP par classe [m] (déjà × pct × coef).
    root_depth, leaf_index : listes (même longueur) [m] et [-] par classe/jour.
    thetacc/thetapf/alpha : props sol couche 1 (par nœud). z11/z22/z33 : épaisseurs [m].
    des : coef extinction Beer (indice foliaire). coef_assech : coef d'assèchement.
    layered : None (fidele : stress de la zone racinaire juge sur la capacite au champ et le
    point de fletrissement de la couche 1), ou ((cc2, pf2), (cc3, pf3)) : stress juge sur l'eau
    utile de chaque couche ponderee par sa part racinaire (2026-10-29, R445). Hydrotel suppose une
    texture homogene ; une couche 1 organique jugeait les couches minerales presque seches.
    matric : None (eau utile ci-dessus), ou un dictionnaire {"layers": ((thetas, n, theta_r, alpha_vg) par couche), "psi50", "shape", "compensation"} (column.water_stress = "matric", 2026-11-26). Le facteur de chaque couche est la loi en S de van Genuchten (1987) sur la succion de sa courbe de rétention ; l'évaporation du sol nu lit celui de la couche 1. La transpiration totale lit l'indice de stress pondéré par les racines omega = somme r_i a_i (Jarvis 1989), r_i part de la profondeur racinaire dans la couche i, par la forme continue omega / (omega_c + (1 - omega_c) omega) : omega_c = 1 sans compensation, plus petit une couche humide compense davantage une couche sèche. La transpiration se répartit entre couches au prorata de r_i a_i : une couche sèche cède sa part aux couches humides. Ni capacité au champ ni point de flétrissement, ni le alpha d'assèchement appris.
    capped_by_demand : faux (clone), la transpiration potentielle vaut (ETP − évaporation interceptée par Beer) × (1,1 − 0,1 × esnu / evapo) : sol de surface sec et couvert dense, l'ETR totale atteint 1,1 × (ETP − evapo), au-delà de l'ETP dès que exp(−des × LAI) < 1/11 (1,045 fois la demande à LAI 5, audit du 2026-12-01). Vrai (column.etr_capped_by_demand), la transpiration potentielle est bornée par ETP − esnu : l'énergie que le sol sec n'emploie pas passe au couvert, sans que le total dépasse la demande.
    Retourne (etr1, etr2, etr3) [m]."""
    z1 = z11
    z2 = z11 + z22
    z3 = z11 + z22 + z33
    etr1 = torch.zeros_like(theta1)
    etr2 = torch.zeros_like(theta1)
    etr3 = torch.zeros_like(theta1)
    # Sous matric, thetacc et thetapf ne sont pas lus (None sous column.vg_direct).
    denom_cc = (thetacc - thetapf) if matric is None else None
    if matric is not None:
        _psi50, _shape, _wc = matric["psi50"], matric["shape"], float(matric["compensation"])
        s1, s2, s3 = (matric_stress(log_suction_vg(th, *layer), _psi50, _shape) for th, layer in zip((theta1, theta2, theta3), matric["layers"]))

    for etp, z, lai in zip(etp_classes, root_depth, leaf_index):
        pos = etp > 0.0
        evapo = etp * torch.exp(-des * lai)
        # évaporation sol nu depuis la couche 1
        if matric is None:
            ftheta1 = torch.clamp((theta1 - thetapf) / denom_cc, 0.0, 1.0)
            kas = _stress(ftheta1, alpha)
        else:
            kas = s1
        esnu = (coef_assech * kas) * evapo
        etr1 = etr1 + torch.where(pos, esnu, torch.zeros_like(esnu))

        # répartition de la profondeur racinaire dans les couches
        dz1 = torch.where(z <= z1, z, torch.full_like(theta1, 0.0)) if not torch.is_tensor(z) else None
        # z peut être scalaire/tenseur ; on calcule dz1/dz2/dz3 par cas (vectorisé)
        zt = z if torch.is_tensor(z) else torch.full_like(theta1, float(z))
        z1t = torch.full_like(theta1, float(z1)) if not torch.is_tensor(z1) else z1
        z2t = torch.full_like(theta1, float(z2)) if not torch.is_tensor(z2) else z2
        z3t = torch.full_like(theta1, float(z3)) if not torch.is_tensor(z3) else z3
        zc = torch.minimum(zt, z3t)   # z plafonné à z3 (cas z>z3)
        dz1 = torch.clamp(torch.minimum(zc, z1t), min=0.0)
        dz2 = torch.clamp(torch.minimum(zc, z2t) - z1t, min=0.0)
        dz3 = torch.clamp(zc - z2t, min=0.0)
        if matric is not None:
            zc_safe = torch.clamp(zc, min=1e-12)
            w1, w2, w3 = dz1 / zc_safe * s1, dz2 / zc_safe * s2, dz3 / zc_safe * s3
            omega = w1 + w2 + w3
            kat = omega / (_wc + (1.0 - _wc) * omega)
            ratio = torch.where(evapo > 0.0, esnu / torch.clamp(evapo, min=1e-12), torch.zeros_like(evapo))
            tp = (coef_assech * kat) * _potential_transpiration(etp, evapo, esnu, ratio, capped_by_demand)
            ok = pos & (zc > 0.0)
            omega_safe = torch.clamp(omega, min=1e-12)
            etr1 = etr1 + torch.where(ok, tp * w1 / omega_safe, torch.zeros_like(tp))
            etr2 = etr2 + torch.where(ok, tp * w2 / omega_safe, torch.zeros_like(tp))
            etr3 = etr3 + torch.where(ok, tp * w3 / omega_safe, torch.zeros_like(tp))
            continue
        theta_rz =(theta1 * dz1 + theta2 * dz2 + theta3 * dz3) / torch.clamp(zc, min=1e-12)
        if layered is None:
            ftheta_rz = torch.clamp((theta_rz - thetapf) / denom_cc, 0.0, 1.0)
        else:
            (cc2, pf2), (cc3, pf3) = layered
            useful = (theta1 - thetapf) * dz1 + (theta2 - pf2) * dz2 + (theta3 - pf3) * dz3
            capacity = (thetacc - thetapf) * dz1 + (cc2 - pf2) * dz2 + (cc3 - pf3) * dz3
            ftheta_rz = torch.clamp(useful / torch.clamp(capacity, min=1e-12), 0.0, 1.0)
        kat = _stress(ftheta_rz, alpha)
        ratio = torch.where(evapo > 0.0, esnu / torch.clamp(evapo, min=1e-12), torch.zeros_like(evapo))
        tp = (coef_assech * kat) * _potential_transpiration(etp, evapo, esnu, ratio, capped_by_demand)

        denom = theta_rz * zc
        ok = pos & (zc > 0.0) & (denom != 0.0)
        etr1 = etr1 + torch.where(ok, tp * (theta1 * dz1) / torch.clamp(denom, min=1e-12), torch.zeros_like(tp))
        etr2 = etr2 + torch.where(ok, tp * (theta2 * dz2) / torch.clamp(denom, min=1e-12), torch.zeros_like(tp))
        etr3 = etr3 + torch.where(ok, tp * (theta3 * dz3) / torch.clamp(denom, min=1e-12), torch.zeros_like(tp))

    return etr1, etr2, etr3


def interp_cycle(jours_bp, valeurs_bp, jour):
    """Interpolation linéaire d'un cycle annuel (def file) au jour julien."""
    import numpy as np
    return float(np.interp(jour, jours_bp, valeurs_bp))
