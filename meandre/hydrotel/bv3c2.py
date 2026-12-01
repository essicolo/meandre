"""Clone FIDÈLE du bilan vertical BV3C2 d'Hydrotel, porté ligne-à-ligne du C++
(github INRS hydrotel, source/bv3c2.cpp) vers PyTorch, vectorisé sur les nœuds,
différentiable. Sous-projet PROPRE, indépendant du reste de méandre.

Source C++ : CalculeRuisselement (l.2175), TriCoucheOct97 (l.1841),
CalculeUHRH (l.751), ConductiviteHydrolique (l.1807), CalculePsi (l.1819).

Mécanismes clés (que le portage précédent ratait) :
  1. RUISSELLEMENT de surface = lruis·fsa + leau·fse + lprec·fsi
     - fsa = fraction perméable (sol) : ruissellement limité par pinf
     - fse = fraction EAU (lacs) : (pluie − ET) ruisselle direct
     - fsi = fraction IMPERMÉABLE : 100 % de la pluie ruisselle
     C'est ça qui génère des pics au pas JOURNALIER sans intensité horaire.
  2. Excès de SATURATION : quand le profil se remplit (couches profondes
     saturent), le surplus REFOULE vers le haut et déborde en couche 1 →
     ruissellement (l.2113 ruis += (theta1−thetas)·z1/dtc).
  3. pinf = min(prec, ks), avec portes GEL (sol gelé+neige<10 → pinf=0) et
     SATURATION (theta1=thetas → pinf=0). Hortonien quasi nul au pas journalier
     (prec=apport/24 < ks), donc les pics viennent de 1 et 2, pas du hortonien.

Unités internes = celles d'Hydrotel : m, m/h, dt en HEURES (24 = journalier).
"""
from __future__ import annotations
import os
import torch

from meandre.utils import settings
from torch import Tensor

# Table proprietehydrolique.sol (Hydrotel) — thetas, thetacc, thetapf, ks(m/h), psis(m), lambda
SOIL_TEXTURES = {
    "sand": dict(thetas=0.417, thetacc=0.091, thetapf=0.033, ks=0.2100, psis=0.1598, lam=0.694),
    "loamy_sand": dict(thetas=0.401, thetacc=0.125, thetapf=0.055, ks=0.0611, psis=0.2058, lam=0.553),
    "sandy_loam": dict(thetas=0.412, thetacc=0.207, thetapf=0.095, ks=0.0259, psis=0.302, lam=0.378),
    "loam": dict(thetas=0.434, thetacc=0.270, thetapf=0.117, ks=0.0132, psis=0.4012, lam=0.252),
    "silt_loam": dict(thetas=0.486, thetacc=0.330, thetapf=0.133, ks=0.0068, psis=0.5087, lam=0.234),
    "clay": dict(thetas=0.385, thetacc=0.396, thetapf=0.272, ks=0.0006, psis=0.856, lam=0.165),
    "peat": dict(thetas=0.930, thetacc=0.275, thetapf=0.050, ks=1.008, psis=0.0103, lam=0.370),
}
EPAISSEUR = (0.21941, 0.15725, 2.65)   # z11, z22, z33 (m), bv3c.csv SLSO
KREC_DEFAULT = 1.2869e-7               # m/h
import os as _os
_DTC_DETACHE = settings.get("debug.detach_dtc")
# Diagnostic (2026-09-26) : MEANDRE_CASCADE_DETACHE=1 detache les quantites deplacees par la
# cascade de saturation et la correction de negativite, pour mesurer leur part dans
# l'explosion du gradient a travers l'humidite du sol. Lu a chaque appel.


_SEMI_IMPLICITE = settings.get("column.semi_implicit_soil")


def _cd(x):
    return x.detach() if settings.get("debug.detach_cascade") else x


CIN_DEFAULT = 0.03                     # VARIATION MAXIMALE (Courant)
DT_H = 24.0                            # pas de temps (heures)


def campbell_K(theta, thetas, ks, b):
    """ConductiviteHydrolique (l.1807) : K = Ks·omega^(2b+3), omega=max(theta/thetas,0.05)."""
    omega = torch.clamp(theta / (thetas + 1e-9), min=0.05)
    return ks * omega.pow(2.0 * b + 3.0)


def campbell_psi(theta, thetas, psis, b, omegpi, mm, nn):
    """CalculePsi (l.1819) : puissance sous omegpi, spline quadratique au-dessus."""
    omega = torch.clamp(theta / (thetas + 1e-9), min=0.05)
    psi_pow = psis * omega.pow(-b)
    psi_spline = -mm * (omega - nn) * (omega - 1.0)
    return torch.where(omega < omegpi, psi_pow, psi_spline)


VG_SE_MAX = 1.0 - 1.0e-6   # saturation effective maximale de van Genuchten, pour des derivees finies a saturation


def vg_K(theta, thetas, ks, n, theta_r):
    """Conductivité de Mualem-van Genuchten : K = Ks·Se^½·(1 − (1 − Se^(1/m))^m)², m = 1 − 1/n."""
    m = 1.0 - 1.0 / n
    # Saturation bornee juste sous 1 : a Se = 1 exactement, (1 − Se^(1/m))^m a une derivee infinie, et le gradient
    # d'une couche saturee devient indefini (2026-11-20 : tous les blocs d'une epoque jetes).
    se = torch.clamp((theta - theta_r) / torch.clamp(thetas - theta_r, min=1e-6), 1e-3, VG_SE_MAX)
    return ks * se.sqrt() * (1.0 - (1.0 - se.pow(1.0 / m)).clamp(min=1e-12).pow(m)).pow(2.0)


def vg_psi(theta, thetas, n, theta_r, alpha):
    """Succion de van Genuchten (m, positive) : psi = (Se^(−1/m) − 1)^(1/n) / alpha."""
    m = 1.0 - 1.0 / n
    se = torch.clamp((theta - theta_r) / torch.clamp(thetas - theta_r, min=1e-6), 1e-3, VG_SE_MAX)
    return (se.pow(-1.0 / m) - 1.0).clamp(min=1e-12).pow(1.0 / n) / alpha


PSI_FC_M = 33.0 / 9.80665      # capacité au champ : succion de 33 kPa, en mètres d'eau
PSI_WP_M = 1500.0 / 9.80665    # point de flétrissement : 1 500 kPa


def vg_through(thetas, theta_fc, theta_wp, n, iterations=60):
    """Teneur résiduelle et alpha de van Genuchten pour que la courbe de rétention passe par la
    capacité au champ et le point de flétrissement du tronçon, n donné.

    Le rapport des succions aux deux points ne dépend que de theta_r : il croît de sa valeur à
    theta_r = 0 vers l'infini quand theta_r approche le point de flétrissement. On le cherche par
    dichotomie ; si le rapport à theta_r = 0 dépasse déjà la cible, theta_r = 0. Alpha s'en déduit
    à la capacité au champ. Aucun paramètre ajusté : les deux points sont ceux du sol.
    """
    m = 1.0 - 1.0 / n
    target = PSI_WP_M / PSI_FC_M

    def x(theta, theta_r):
        se = torch.clamp((theta - theta_r) / torch.clamp(thetas - theta_r, min=1e-6), 1e-6, 1.0)
        return (se.pow(-1.0 / m) - 1.0).clamp(min=1e-12).pow(1.0 / n)

    with torch.no_grad():
        lo = torch.zeros_like(theta_wp)
        hi = theta_wp * 0.999
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            above = x(theta_wp, mid) / x(theta_fc, mid) > target
            hi = torch.where(above, mid, hi)
            lo = torch.where(above, lo, mid)
        at_zero = x(theta_wp, torch.zeros_like(lo)) / x(theta_fc, torch.zeros_like(lo)) > target
        theta_r = torch.where(at_zero, torch.zeros_like(lo), 0.5 * (lo + hi))
    if settings.get("column.retention_implicit_gradient"):
        # Théorème des fonctions implicites (2026-11-26) : g(θr, θs, θfc, θwp, n) = ln x(θwp) − ln x(θfc) − ln cible = 0 à la racine ; un pas de Newton
        # θr − g / (∂g/∂θr), la dérivée détachée, garde la valeur et donne dθr/dp = −(∂g/∂p) / (∂g/∂θr). Sans lui, le point de flétrissement n'a aucun gradient.
        r0 = theta_r.detach().requires_grad_(True)
        with torch.enable_grad():
            g0 = torch.log(x(theta_wp.detach(), r0)) - torch.log(x(theta_fc.detach(), r0))
            dg, = torch.autograd.grad(g0.sum(), r0)
        g = torch.log(x(theta_wp, theta_r)) - torch.log(x(theta_fc, theta_r)) - torch.log(torch.as_tensor(target, dtype=theta_r.dtype))
        step = g / torch.where(dg.abs() > 1e-12, dg, torch.ones_like(dg))
        theta_r = torch.where(at_zero, theta_r, theta_r - (step - step.detach()))
    alpha = x(theta_fc, theta_r) / PSI_FC_M
    return theta_r, alpha


INTERLAYER_RULES = ("max", "harmonic", "geometric", "suction_path")
PATH_SUCTION_MIN_M = 1.0e-4   # plancher numérique de la succion (m) pour en prendre le logarithme ; un sol à 0,1 mm de succion est saturé


def interlayer_conductivity(k_a: torch.Tensor, k_b: torch.Tensor, rule: str) -> torch.Tensor:
    """Conductivité du flux de Darcy entre les nœuds de deux couches voisines (`column.interlayer_conductivity`), dans l'unité de k_a et k_b.

    max : celle de la couche la plus conductrice (clone du C++). harmonic : deux résistances en série, exacte entre deux couches saturées ; entre une couche humide et une couche sèche elle laisse gouverner la sèche, et le flux décroît quand le sous-sol s'assèche. geometric : racine du produit (Haverkamp et Vauclin, 1979), qui suit l'écoulement permanent intégré entre les deux nœuds à moins d'un facteur deux tant que la couche du dessous reste au-dessus de 0,40 de sa porosité, et la prive à son tour plus bas (tests/test_interlayer_conductivity.py). La règle suction_path, qui lit les succions, est dans `suction_path_conductivity`.
    """
    if rule == "max":
        return torch.maximum(k_a, k_b)
    if rule == "harmonic":
        return 2.0 * k_a * k_b / torch.clamp(k_a + k_b, min=1e-30)
    if rule == "geometric":
        # Une couche sans conductivité (zéro exact en simple précision, sol très sec) donne un flux exactement nul, comme sous la moyenne harmonique : un flux minuscule mais non nul passait la garde du sous-pas de Courant, dont la dérivée débordait (blocs d'entraînement jetés, 2026-11-23).
        positive = (k_a > 0) & (k_b > 0)
        one = torch.ones_like(k_a)
        return torch.where(positive, torch.sqrt(torch.where(positive, k_a, one)) * torch.sqrt(torch.where(positive, k_b, one)), torch.zeros_like(k_a))
    raise ValueError(f"column.interlayer_conductivity = {rule!r} : attendu l'une de {INTERLAYER_RULES}")


def exchange_flux(k: torch.Tensor, suction_above: torch.Tensor, suction_below: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """Flux de Darcy entre deux points superposés, positif vers le bas : q = k ((s_dessous − s_dessus) / distance + 1), succions en m, distance verticale en m."""
    return k * ((suction_below - suction_above) / distance + 1.0)


def vg_K_of_suction(psi, ks, n, alpha):
    """Conductivité de Mualem-van Genuchten en fonction de la succion (m, positive) : Se = (1 + (alpha·psi)^n)^(−m), puis la même expression que `vg_K`."""
    m = 1.0 - 1.0 / n
    se = torch.clamp((1.0 + (alpha * psi).pow(n)).pow(-m), 1e-3, VG_SE_MAX)
    return ks * se.sqrt() * (1.0 - (1.0 - se.pow(1.0 / m)).clamp(min=1e-12).pow(m)).pow(2.0)


def _series(k_a, k_b, z_a, z_b):
    """Deux demi-couches en série : (z_a + z_b) / (z_a / k_a + z_b / k_b), nulle dès que l'une ne conduit pas."""
    denominator = z_a * k_b + z_b * k_a
    positive = denominator > 0
    return torch.where(positive, (z_a + z_b) * k_a * k_b / torch.where(positive, denominator, torch.ones_like(denominator)), torch.zeros_like(denominator))


def gauss_legendre(points: int) -> tuple:
    """Abscisses et poids de Gauss-Legendre sur [−1, 1], en couples de nombres flottants."""
    import numpy as _np
    nodes, weights = _np.polynomial.legendre.leggauss(int(points))
    return tuple((float(x), float(w)) for x, w in zip(nodes, weights))


def suction_path_conductivity(psi_a, psi_b, k_of_psi_a, k_of_psi_b, z_a, z_b, nodes: tuple, span: float) -> torch.Tensor:
    """Conductivité d'interface (unité de k) déduite de la loi de Darcy-Buckingham : moyenne, le long du chemin de succion entre les deux nœuds, de la conductivité des deux demi-couches en série à succion égale.

    k = ∫ K_série(ψ) dψ / (ψ_b − ψ_a), de la succion du nœud a à celle du nœud b (m), K_série(ψ) = (z_a + z_b) / (z_a / K_a(ψ) + z_b / K_b(ψ)), z les épaisseurs des couches (m). Le flux q = k × ((ψ_b − ψ_a) / Δz + 1) vaut alors la différence des potentiels de Kirchhoff sur la distance des nœuds, plus la gravité : quand la couche du dessous s'assèche, il tend vers une limite fixée par la couche humide, au lieu de décroître. À succion égale la règle rend la moyenne harmonique pondérée par les épaisseurs.

    Quadrature de Gauss-Legendre (`nodes`, rendus par `gauss_legendre`) en logarithme de la succion, sur au plus `span` facteurs e comptés depuis le nœud le plus humide ; au-delà la conductivité est négligeable et la queue de l'intégrale est omise.
    """
    lo = torch.clamp(torch.minimum(psi_a, psi_b), min=PATH_SUCTION_MIN_M)
    hi = torch.clamp(torch.maximum(psi_a, psi_b), min=PATH_SUCTION_MIN_M)
    true_span = torch.clamp(torch.log(hi / lo), min=1e-6)
    used = torch.clamp(true_span, max=float(span))
    total = torch.zeros_like(lo)
    for x, w in nodes:
        ratio = torch.exp(0.5 * (x + 1.0) * used)
        psi = lo * ratio
        total = total + 0.5 * w * _series(k_of_psi_a(psi), k_of_psi_b(psi), z_a, z_b) * ratio
    return total * used / torch.expm1(true_span)


def suction_path_slopes(psi_a, psi_b, k_a, k_b, k_ab, k_of_psi_a, k_of_psi_b, z_a, z_b, dk_a, dk_b, dpsi_a, dpsi_b):
    """Dérivées de la conductivité du chemin de succion par rapport aux teneurs en eau des nœuds a et b, pour la jacobienne approchée du schéma semi-implicite.

    Règle de Leibniz : ∂k/∂ψ_a = (k − K_série(ψ_a)) / (ψ_b − ψ_a) et ∂k/∂ψ_b = (K_série(ψ_b) − k) / (ψ_b − ψ_a), multipliées par dψ/dθ de chaque nœud (dpsi_a, dpsi_b). Quand les deux succions se rejoignent (écart sous 1 %), la limite est la moitié de la dérivée de K_série, écrite avec les dérivées dk/dθ des nœuds (dk_a, dk_b).
    """
    lo_a = torch.clamp(psi_a, min=PATH_SUCTION_MIN_M)
    lo_b = torch.clamp(psi_b, min=PATH_SUCTION_MIN_M)
    k_b_at_a = k_of_psi_b(lo_a)
    k_a_at_b = k_of_psi_a(lo_b)
    series_a = _series(k_a, k_b_at_a, z_a, z_b)
    series_b = _series(k_a_at_b, k_b, z_a, z_b)
    gap = lo_b - lo_a
    far = gap.abs() > 1e-2 * torch.maximum(lo_a, lo_b)
    safe_gap = torch.where(far, gap, torch.ones_like(gap))
    # Limite à succion égale : d K_série / dθ du nœud, par ses deux dérivées partielles ; la conductivité de l'autre demi-couche suit la succion du nœud.
    denominator = torch.clamp(z_a * k_b + z_b * k_a, min=1e-30) ** 2
    part_a = (z_a + z_b) * z_a * k_b * k_b / denominator
    part_b = (z_a + z_b) * z_b * k_a * k_a / denominator
    cross_a = torch.where(dpsi_b.abs() > 1e-12, dk_b * dpsi_a / torch.where(dpsi_b.abs() > 1e-12, dpsi_b, torch.ones_like(dpsi_b)), torch.zeros_like(dk_b))
    cross_b = torch.where(dpsi_a.abs() > 1e-12, dk_a * dpsi_b / torch.where(dpsi_a.abs() > 1e-12, dpsi_a, torch.ones_like(dpsi_a)), torch.zeros_like(dk_a))
    slope_a = torch.where(far, (k_ab - series_a) / safe_gap * dpsi_a, 0.5 * (part_a * dk_a + part_b * cross_a))
    slope_b = torch.where(far, (series_b - k_ab) / safe_gap * dpsi_b, 0.5 * (part_b * dk_b + part_a * cross_b))
    return slope_a, slope_b


def init_spline_coeffs(b):
    """omegpi, mm, nn pour le raccord C1 de psi (bv3c2.cpp Initialise, ~l.400-416).
    omegpi=(1+2b)/(2+2b). À omegpi, psi_pow et sa dérivée doivent égaler la spline
    psi=-mm(omega-nn)(omega-1) avec psi(1)=0."""
    omegpi = (1.0 + 2.0 * b) / (2.0 + 2.0 * b)
    # NOTE Hydrotel calcule mm, nn à l'init depuis psis,b ; on reconstruit le
    # raccord C1 : psi_pow(omegpi)=psis·omegpi^-b ; dpsi=-psis·b·omegpi^(-b-1).
    # Pour la spline psi=-mm(omega-nn)(omega-1) : psi(1)=0 ok ;
    # psi(omegpi)=-mm(omegpi-nn)(omegpi-1) ; psi'(omega)=-mm(2omega-nn-1).
    # On résout mm, nn pour valeur+dérivée continues en omegpi.
    return omegpi


class BV3C2Clone(torch.nn.Module):
    """Bilan vertical BV3C2 fidèle, un pas de temps (journalier), vectorisé."""

    def __init__(self, n_substep=48, static=False, frozen_gate_continuous=False):
        super().__init__()
        self.n_substep = n_substep   # sous-pas internes (le C++ adapte ; on fixe)
        # EXP-2 : porte de gel CONTINUE sur l'infiltration. Le clone fidèle coupe
        # pinf=0 dès frost>0 (binaire). Ici pinf = min(prec,ks1)·(1−froz_frac),
        # cohérent avec le drainage déjà continu (throttle=1−froz_frac). Plus
        # physique (gel partiel → infiltration partielle), et relève potentiellement
        # les pics de freshet (gel → plus de ruissellement de fonte). Opt-in.
        self.frozen_gate_continuous = bool(frozen_gate_continuous)
        # Porte SURFACIQUE (2026-09-28), à la manière de Koren et al. (1999) : la part gelée
        # de la couche de surface est la part IMPERMÉABLE de l'aire, et la pluie qui y tombe
        # ruisselle. La porte continue, qui réduit la conductivité, ne mord presque jamais
        # parce que la conductivité saturée dépasse de loin l'intensité d'une pluie d'hiver.
        self.frozen_gate_areal = False
        # Reglages relus a la construction : les constantes de module ci-dessus sont evaluees
        # a l'import, avant que le pilote ne lise son fichier de configuration.
        self.semi_implicite = settings.get("column.semi_implicit_soil")
        # static=True : pas de break data-dépendant (les itérations no-op après
        # convergence sont idempotentes, dtc=0). Permet torch.compile (pas de
        # synchro GPU `bool().all()` par itération, boucle statique fusionnable).
        # Résultats IDENTIQUES au mode break à n_substep égal. À réserver à un
        # n_substep modéré (ex. 48) — PAS à la validation n_substep=1500.
        self.static = static

    def forward(self, theta1, theta2, theta3, apport_mm, etp_mm,
                frozen_depth_cm, swe_mm, p, etr1_mm=None, etr2_mm=None, etr3_mm=None, etp_water_mm=None):
        """Un pas de temps BV3C2. theta en m3/m3, apport/etp en mm/jour.
        p : dict de tenseurs par nœud (thetas/ks/psis/b/omegpi/mm/nn par couche,
        z1/z2/z3, slope, krec, cin, fsa/fse/fsi, coef_recharge).
        Retourne prod_surf, prod_hypo, prod_base (mm), recharge (mm), thetas new."""
        eps = 1e-9
        z1, z2, z3 = p["z1"], p["z2"], p["z3"]
        ths1, ths2, ths3 = p["thetas1"], p["thetas2"], p["thetas3"]
        ks1, ks2, ks3 = p["ks1"], p["ks2"], p["ks3"]
        # Ruissellement pris sur l'apport AVANT le sol (aire contributive, processus « runoff »
        # declares). Processus de la fraction SOL (fsa) : les fractions eau (fse) et impermeable
        # (fsi) recoivent l'apport TOTAL.
        runoff_before_soil = torch.zeros_like(apport_mm)
        apport_total_mm = apport_mm
        # ── AIRE CONTRIBUTIVE VARIABLE (2026-10-16, R386, opt-in MEANDRE_VSA_B) ──
        # Une part de l'apport, croissante avec l'humidite de la couche de surface, ruisselle
        # directement : les bandes riveraines et bas de versant satures, forme VIC/TOPMODEL,
        # part = (theta1/thetas1)^b. Le clone n'avait de ruissellement de saturation que si
        # toute la couche 1 saturait, ce qui n'arrive jamais a l'echelle du troncon ; les
        # orages d'ete rendaient 0,64 du volume d'evenement observe (0,32 en Monteregie).
        # Retire de l'apport du sol, ajoute au ruissellement de fsa.
        _vsa = settings.get("column.saturated_area_exponent")
        # RUISSELLEMENT DECLARE (2026-10-30, R447) : un processus « runoff » du profil, par
        # exemple SPILL_GW, prend la place de l'aire contributive ci-dessous ; il n'ajoute aucun etat.
        _profile_runoff = p.get("soil_profile")
        _declared_runoff = [q for q in getattr(_profile_runoff, "processes", ()) if q.kind == "runoff"]
        _r_decl_out = torch.zeros_like(apport_mm)
        if _declared_runoff:
            _r_decl = torch.zeros_like(apport_mm)
            for q in _declared_runoff:
                _ctx = {"input": apport_mm / 1000.0}
                # Le stock de nappe de la veille (m), posé par la colonne quand la nappe libre
                # est activée : la manette des formes d'aire saturée comme SPILL_GW.
                if p.get("s_gw") is not None:
                    _ctx["s_gw"] = p["s_gw"]
                _r_decl = _r_decl + q.flux(_ctx)
            _r_decl = torch.minimum(_r_decl * 1000.0, apport_mm)
            _r_decl_out = _r_decl
            apport_mm = apport_mm - _r_decl
            runoff_before_soil = runoff_before_soil + _r_decl
            _vsa = None
        if p.get("saturated_fraction") is not None and not _declared_runoff:
            # AIRE SATUREE COMMANDEE PAR LA NAPPE (column.saturated_area_law = water_table, 2026-11-25) : la pluie tombee sur la
            # part du troncon ou la nappe affleure ruisselle ; la part vient de la colonne (meandre/vertical/saturated_area.py).
            _r_sat = apport_mm * torch.clamp(p["saturated_fraction"], 0.0, 1.0)
            apport_mm = apport_mm - _r_sat
            runoff_before_soil = runoff_before_soil + _r_sat
            _vsa = None
        if _vsa is not None:
            _se1 = torch.clamp(theta1 / torch.clamp(ths1, min=1e-6), 0.0, 1.0)
            if settings.get("column.saturated_area_exponent_from_field") and p.get("vsa_exponent") is not None:
                # Exposant par troncon, sortie du champ spatial (R672) ; plancher de la saturation pour que la derivee en b, se^b ln se, reste finie.
                _r_vsa = apport_mm * torch.clamp(_se1, min=1e-6) ** p["vsa_exponent"]
            else:
                _r_vsa = apport_mm * _se1 ** float(_vsa)
            apport_mm = apport_mm - _r_vsa
            runoff_before_soil = runoff_before_soil + _r_vsa
        b1, b2, b3 = p["b1"], p["b2"], p["b3"]
        psis1, psis2, psis3 = p["psis1"], p["psis2"], p["psis3"]
        krec, slope, cin = p["krec"], p["slope"], p["cin"]
        fsa, fse, fsi = p["fsa"], p["fse"], p["fsi"]
        coef_rech = p["coef_recharge"]

        # ── CalculeRuisselement (l.2175) : prec constant ; pinf/ruis RECALCULÉS
        # CHAQUE sous-pas dans la boucle (porte theta1==thetas sur le t1 COURANT). ──
        prec = (apport_mm / 1000.0) / DT_H              # mm/j -> m/h
        # Le clone ne ferme le sol gele que sous moins de 10 mm de neige, alors que le module
        # de gel tient deja compte de l'isolation du manteau : la condition compte deux fois
        # la neige, et laisse s'infiltrer les redoux d'hiver sur sol gele (2026-09-29).
        # Le seuil de 10 mm est celui d'Hydrotel ; il est declare depuis le 2026-11-24 (R649) pour pouvoir juger la porte sous le manteau.
        frozen = (frozen_depth_cm > 0.0) & (swe_mm < settings.get("column.frozen_gate_snow_cutoff_mm"))
        # Amplitude de la porte continue (2026-10-23) : mesurée contre la réponse observée aux pluies
        # d'automne, la porte d'amplitude 1 ruisselle deux à trois fois trop sur sol gelé sans neige.
        _gate_amp = settings.get("column.frozen_gate_amplitude")

        # ── Sous-pas internes adaptatifs (TriCoucheOct97), accumulation lames ──
        # FIDÈLE Hydrotel : PAS de clamp de flux. On laisse theta dépasser thetas
        # puis on cascade le surplus en RUISSELLEMENT (l.2113), et on gère la
        # négativité en refoulant depuis les couches voisines (l.2118-2158). La
        # stabilité vient du sous-pas ADAPTATIF Courant (|flux·dtc/(theta·z)|<cin,
        # l.1954-2031), pas d'un clamp qui tuait la saturation.
        sin_slope = torch.sin(torch.atan(slope))
        et_mh = (etp_mm / 1000.0) / DT_H
        e1 = (etr1_mm / 1000.0 / DT_H) if etr1_mm is not None else et_mh
        e2 = (etr2_mm / 1000.0 / DT_H) if etr2_mm is not None else torch.zeros_like(et_mh)
        e3 = (etr3_mm / 1000.0 / DT_H) if etr3_mm is not None else torch.zeros_like(et_mh)
        cin = p["cin"]
        t1, t2, t3 = theta1, theta2, theta3
        lruis = torch.zeros_like(t1); lhyp = torch.zeros_like(t1); lbase = torch.zeros_like(t1)
        keep = settings.get("diagnostics.kept") or ""
        trace_layer3 = "layer3_lateral" in (name.strip() for name in keep.split(","))
        if trace_layer3:
            lateral3 = torch.zeros_like(t1)
        froz_frac = torch.clamp(frozen_depth_cm / 100.0 / z1, 0.0, 1.0)
        # Le gel freine aussi le drainage de la couche 1 ; même amplitude que la porte d'infiltration.
        throttle = torch.where(frozen, torch.clamp(1.0 - _gate_amp * froz_frac, 0.0, 1.0), torch.ones_like(t1))
        # FREIN PAR COUCHE (column.frozen_throttle = per_layer, 2026-11-24). Le clone applique a tous les flux la part gelee de la
        # couche 1 : un front a 30 cm coupe aussi les couches 2 et 3, qui ne sont gelees qu'en partie ou pas du tout, et l'etiage
        # d'hiver s'effondre des que la porte agit longtemps (R651). Ici chaque flux suit la part gelee de la couche qui le porte.
        _per_layer = settings.get("column.frozen_throttle") == "per_layer"
        if _per_layer:
            _depth_m = frozen_depth_cm / 100.0
            _share2 = torch.clamp((_depth_m - z1) / z2, 0.0, 1.0)
            _share3 = torch.clamp((_depth_m - z1 - z2) / z3, 0.0, 1.0)
            throttle2 = torch.where(frozen, torch.clamp(1.0 - _gate_amp * _share2, 0.0, 1.0), torch.ones_like(t1))
            throttle3 = torch.where(frozen, torch.clamp(1.0 - _gate_amp * _share3, 0.0, 1.0), torch.ones_like(t1))
        else:
            throttle2 = throttle3 = throttle
        # IMPEDANCE DE LA GLACE (column.frozen_conductivity = ice_impedance, 2026-11-25) : la glace des pores reduit la conductivite de
        # chaque couche, K · 10^(−Ω F_glace), F_glace = part gelee de la couche × θ/θs (Hansson et al. 2004 ; Swenson et al. 2012).
        # Les portes du clone (seuil de neige, amplitude, facteur 0,5 du drainage profond) sont neutralisees.
        _ice = settings.get("column.frozen_conductivity") == "ice_impedance"
        if _ice:
            _omega = float(settings.get("column.ice_impedance_omega"))
            _d_m = frozen_depth_cm / 100.0
            _shares = (torch.clamp(_d_m / z1, 0.0, 1.0), torch.clamp((_d_m - z1) / z2, 0.0, 1.0), torch.clamp((_d_m - z1 - z2) / z3, 0.0, 1.0))
            _imp = tuple(torch.pow(10.0, -_omega * _s * torch.clamp(_th / torch.clamp(_ths, min=1e-6), 0.0, 1.0)) for _s, _th, _ths in zip(_shares, (t1, t2, t3), (ths1, ths2, ths3)))
            throttle = throttle2 = throttle3 = torch.ones_like(t1)
            frozen = torch.zeros_like(frozen)
            _per_layer = True
        elif settings.get("column.frozen_conductivity") != "gate":
            raise ValueError(f"column.frozen_conductivity inconnu : {settings.get('column.frozen_conductivity')}")
        # PERCOLATION PAR DARCY SEUL (2026-11-26, SOL-7). `column.deep_drainage_frost = layer_share` remplace le facteur 0,5 du clone
        # par le frein de la couche 3 seule, nul tant que le gel n'atteint pas son sommet, donc sans saut au premier millimetre de
        # gel, et sans seuil de neige (le module de gel compte deja l'isolation du manteau). `groundwater.percolation_ceiling = none`
        # retire le plafond du processus de percolation declare.
        _perc_frost = settings.get("column.deep_drainage_frost")
        if _perc_frost not in ("half", "layer_share"):
            raise ValueError(f"column.deep_drainage_frost inconnu : {_perc_frost}")
        if _perc_frost == "layer_share":
            _perc_share3 = torch.clamp((frozen_depth_cm / 100.0 - z1 - z2) / z3, 0.0, 1.0)
            _perc_throttle = torch.clamp(1.0 - _gate_amp * _perc_share3, 0.0, 1.0)
        _ceiling_rule = settings.get("groundwater.percolation_ceiling")
        if _ceiling_rule not in ("declared", "none"):
            raise ValueError(f"groundwater.percolation_ceiling inconnu : {_ceiling_rule}")
        _ceiling_off = _ceiling_rule == "none"
        tr = torch.full_like(t1, DT_H)                  # temps restant (h) par nœud
        fdtcmin = DT_H / (24.0 * 60.0 * 60.0 * 1000.0)  # _fDTCMin C++ (l.744)

        # RETENTION ET CONDUCTIVITE (2026-11-03) : Campbell par defaut (clone fidele), ou
        # Mualem-van Genuchten quand la colonne pose vg_n/vg_alpha/theta_r (column.retention).
        if p.get("vg_alpha1") is not None:
            _K1 = lambda t: vg_K(t, ths1, ks1, p["vg_n1"], p["theta_r1"])
            _K2 = lambda t: vg_K(t, ths2, ks2, p["vg_n2"], p["theta_r2"])
            _K3 = lambda t: vg_K(t, ths3, ks3, p["vg_n3"], p["theta_r3"])
            _P1 = lambda t: vg_psi(t, ths1, p["vg_n1"], p["theta_r1"], p["vg_alpha1"])
            _P2 = lambda t: vg_psi(t, ths2, p["vg_n2"], p["theta_r2"], p["vg_alpha2"])
            _P3 = lambda t: vg_psi(t, ths3, p["vg_n3"], p["theta_r3"], p["vg_alpha3"])
            _KS1 = lambda s: vg_K_of_suction(s, ks1, p["vg_n1"], p["vg_alpha1"])
            _KS2 = lambda s: vg_K_of_suction(s, ks2, p["vg_n2"], p["vg_alpha2"])
            _KS3 = lambda s: vg_K_of_suction(s, ks3, p["vg_n3"], p["vg_alpha3"])
        else:
            _KS1 = _KS2 = _KS3 = None
            _K1 = lambda t: campbell_K(t, ths1, ks1, b1)
            _K2 = lambda t: campbell_K(t, ths2, ks2, b2)
            _K3 = lambda t: campbell_K(t, ths3, ks3, b3)
            _P1 = lambda t: campbell_psi(t, ths1, psis1, b1, p["omegpi1"], p["mm1"], p["nn1"])
            _P2 = lambda t: campbell_psi(t, ths2, psis2, b2, p["omegpi2"], p["mm2"], p["nn2"])
            _P3 = lambda t: campbell_psi(t, ths3, psis3, b3, p["omegpi3"], p["mm3"], p["nn3"])

        if _ice:
            _scaled = lambda fn, i: (lambda x: fn(x) * i)
            _K1, _K2, _K3 = _scaled(_K1, _imp[0]), _scaled(_K2, _imp[1]), _scaled(_K3, _imp[2])
            if _KS1 is not None:
                _KS1, _KS2, _KS3 = _scaled(_KS1, _imp[0]), _scaled(_KS2, _imp[1]), _scaled(_KS3, _imp[2])
        _ks2_flow, _ks3_flow = (ks2 * _imp[1], ks3 * _imp[2]) if _ice else (ks2, ks3)
        # Conductivite entre couches (column.interlayer_conductivity) : max du clone, moyenne harmonique ou geometrique.
        _rule = settings.get("column.interlayer_conductivity")
        _path = _rule == "suction_path"
        if _path:
            if _KS1 is None:
                raise ValueError("column.interlayer_conductivity = 'suction_path' demande column.retention = 'van_genuchten' : la courbe de Campbell du clone n'a pas de conductivité écrite en fonction de la succion")
            _path_nodes = gauss_legendre(settings.get("column.interlayer_path_points"))
            _path_span = float(settings.get("column.interlayer_path_span"))
        _profile = p.get("soil_profile")
        # SUCCION D'INTERFACE AU SOMMET DE LA COUCHE 3 (column.interface_suction = hydrostatic_top, 2026-11-28) : l'echange 2-3 lit la
        # succion du sommet de la couche 3 a l'equilibre hydrostatique, z3 - w, a z2 / 2 du milieu de la couche 2, et la conductivite
        # de la couche 3 a cette succion ; une couche 3 epaisse rend alors l'eau de sa zone saturee aux racines.
        _top = settings.get("column.interface_suction") == "hydrostatic_top"
        if _top:
            if p.get("hydrostatic3") is None or _KS3 is None:
                raise ValueError("column.interface_suction = 'hydrostatic_top' demande column.lateral_transmissivity = 'hydrostatic' et column.retention = 'van_genuchten'")
            if _path:
                raise ValueError("column.interface_suction = 'hydrostatic_top' n'est pas ecrit pour column.interlayer_conductivity = 'suction_path'")
            from meandre.vertical.hydrostatic import top_suction as _top_suction
            _theta_bar3 = p["hydrostatic3"][0]
            _P3i = lambda t: _top_suction(t, _theta_bar3, z3)
            _K3i = lambda t: _KS3(_P3i(t))
            _d23 = 0.5 * z2
        elif settings.get("column.interface_suction") != "layer_mean":
            raise ValueError(f"column.interface_suction inconnu : {settings.get('column.interface_suction')}")
        else:
            _P3i, _K3i, _d23 = _P3, _K3, 0.5 * (z2 + z3)

        def _outflows(t2_, t3_, k2_, k3_):
            """Sorties propres aux couches 2 et 3 (m/h) : latérale de la couche 2, latérale et percolation de la couche 3, freins de gel compris."""
            q2_ = k2_ * sin_slope * z2
            # Couche 3 du clone : aucune sortie laterale, percolation lineaire en teneur en eau.
            q3_lat_ = torch.zeros_like(q2_)
            q3_ = krec * z3 * t3_
            # ── PROFIL DE SOL DECLARE (opt-in, 2026-09-20) ───────────────────
            # Quand une section `[soil]` declare des processus par couche, elle REMPLACE
            # les sorties calculees ci-dessus. Une couche sans processus declare n'a pas
            # de flux : la declaration est complete, comme chez Raven, et non un ajout aux
            # branches historiques. Sans declaration, rien de ce qui precede ne change et
            # le clone reste fidele au binaire C++.
            if _profile is not None:
                _ctx2 = {"theta": t2_, "theta_fc": p.get("thetacc2"), "thickness": z2,
                         "conductivity": k2_, "k_sat": _ks2_flow, "sin_slope": sin_slope, "porosity": ths2,
                         "theta_wp": p.get("thetapf2"), "agri_frac": p.get("agri_frac"), "visc": p.get("visc2"),
                         "hillslope_length_m": p.get("hillslope_length_m"), "hillslope_length_checked": p.get("hillslope_length_checked", False),
                         "hydrostatic": p.get("hydrostatic2"), "river_bed_depth_m": p.get("river_bed_depth_m"), "base_depth_m": z1 + z2}
                _ctx3 = {"theta": t3_, "theta_fc": p.get("thetacc3"), "thickness": z3,
                         "conductivity": k3_, "k_sat": _ks3_flow, "sin_slope": sin_slope, "porosity": ths3,
                         "theta_wp": p.get("thetapf3"), "agri_frac": p.get("agri_frac"), "visc": p.get("visc3"),
                         "hillslope_length_m": p.get("hillslope_length_m"), "hillslope_length_checked": p.get("hillslope_length_checked", False),
                         "hydrostatic": p.get("hydrostatic3"), "percolation_ceiling_off": _ceiling_off, "river_bed_depth_m": p.get("river_bed_depth_m"), "base_depth_m": z1 + z2 + z3}
                _zero = torch.zeros_like(q2_)
                _q2 = _profile.total(2, "lateral", _ctx2)
                q2_ = _zero if _q2 is None else _q2
                _q3l = _profile.total(3, "lateral", _ctx3)
                q3_lat_ = _zero if _q3l is None else _q3l
                _q3 = _profile.total(3, "percolation", _ctx3)
                q3_ = _zero if _q3 is None else _q3
            q2_ = q2_ * throttle2
            q3_lat_ = q3_lat_ * throttle3
            # Porte de gel sur le drainage profond. Hydrotel le divise par deux des que le
            # sol est gele, ce qui couvre la fonte : mesure du 2026-09-18 sur l'Outaouais,
            # la teneur en eau de L3 culmine en avril mais la recharge y atteint son
            # MINIMUM annuel, inversion qu'aucun autre terme de q3 ne peut produire. Le
            # facteur est expose pour pouvoir juger la porte ; 0.5 == fidele.
            if _per_layer:
                q3_ = q3_ * throttle3
            elif _perc_frost == "layer_share":
                q3_ = q3_ * _perc_throttle
            else:
                q3_ = torch.where(frozen, q3_ * p.get("l3_gel_facteur", 0.5), q3_)
            # Gradient disponible sous le profil : 1 quand la nappe est loin, 0 quand elle
            # affleure la base du sol. Absent du dictionnaire = clone fidele.
            if "l3_gradient" in p:
                q3_ = q3_ * p["l3_gradient"]
            if p.get("water_table_distance_m") is not None:
                # Darcy entre le milieu de la couche 3 (succion s3) et la nappe (pression nulle) a la distance d (groundwater.deep_drainage_gradient = darcy).
                _d = p["water_table_distance_m"]
                q3_ = q3_ * torch.clamp((_d - _P3(t3_)) / torch.clamp(_d, min=1e-3), 0.0, 1.0)
            return q2_, q3_lat_, q3_

        # SORTIES IMPLICITES (column.implicit_outflows, 2026-11-25). Le critere de Courant ne surveille que les couches 1 et 2 : un jour
        # sans apport, la couche 3 avance d'une journee entiere en un seul sous-pas, et sa sortie laterale de Dupuit, dont le taux
        # f K_sat sin(pente) / (L (theta_s - theta_fc)) atteint trois par jour sur un versant raide, depasse la capacite au champ puis
        # s'eteint, un jour sur deux (R664). Le reglage ajoute a la jacobienne semi-implicite la derivee de chaque sortie propre a sa couche.
        _implicit_out = settings.get("column.implicit_outflows")
        for _ in range(self.n_substep):                 # cap d'itérations (sécurité)
            k1 = _K1(t1); k2 = _K2(t2); k3 = _K3(t3)
            ps1 = _P1(t1); ps2 = _P2(t2); ps3 = _P3(t3)
            if _path:
                k12 = suction_path_conductivity(ps1, ps2, _KS1, _KS2, z1, z2, _path_nodes, _path_span)
                k23 = suction_path_conductivity(ps2, ps3, _KS2, _KS3, z2, z3, _path_nodes, _path_span)
            elif _top:
                ps3i = _P3i(t3); k3i = _K3i(t3)
                k12 = interlayer_conductivity(k1, k2, _rule); k23 = interlayer_conductivity(k2, k3i, _rule)
            else:
                k12 = interlayer_conductivity(k1, k2, _rule); k23 = interlayer_conductivity(k2, k3, _rule)
            qq12 = k12 * (2.0 * (ps2 - ps1) / (z1 + z2) + 1.0)
            if _top:
                qq23 = exchange_flux(k23, ps2, ps3i, _d23)
            else:
                qq23 = k23 * (2.0 * (ps3 - ps2) / (z2 + z3) + 1.0)
            q2, q3_lat, q3 = _outflows(t2, t3, k2, k3)
            qq12 = qq12 * throttle; qq23 = qq23 * throttle2
            # CalculeRuisselement (l.2191-2201) sur t1 COURANT : si t1 saturé,
            # pinf=0 → toute la pluie part en hortonien ; sinon pinf=min(prec,ks).
            omega1_sat = t1 >= (ths1 - 1e-4)
            if self.frozen_gate_areal:
                imperm = froz_frac * frozen.to(froz_frac.dtype)
                pinf = torch.where(omega1_sat, torch.zeros_like(prec), (1.0 - imperm) * torch.minimum(prec, ks1))
            elif self.frozen_gate_continuous:
                # EXP-2 : capacité d'infiltration réduite CONTINÛMENT par le gel
                # (froz_frac de Rankinen, qui tient déjà compte de l'isolation neige).
                # La reduction ne s'applique que hors manteau protecteur (moins de 10 mm de
                # neige), comme la regle d'origine : sous la neige le sol reste permeable, et
                # l'ignorer faisait perdre l'hiver en Outaouais (correlation 0,57 -> 0,33, 2026-09-28).
                infil_cap = torch.minimum(prec, ks1 * (1.0 - _gate_amp * froz_frac * frozen.to(froz_frac.dtype)))
                pinf = torch.where(omega1_sat, torch.zeros_like(prec), infil_cap)
            else:
                pinf = torch.where(frozen | omega1_sat, torch.zeros_like(prec), torch.minimum(prec, ks1))
            if _ice:
                pinf = torch.where(omega1_sat, torch.zeros_like(prec), torch.minimum(prec, ks1 * _imp[0]))
            ruis_rate = torch.clamp(prec - pinf, min=0.0)   # m/h (hortonien)
            # ── dtc FIDÈLE C++ (l.1925-2034) : flux relatifs, test Courant, dtcTemp
            # quantifié pas/(iVal+1|+2) en min avec l'échelle {48,288,1152}. ──
            q12z = qq12 / z1; q23z = qq23 / z2; q2s = q2 / z2
            one = torch.ones_like(tr)
            dtc0 = torch.where(pinf > 0.0, torch.minimum(tr, one), tr)   # cap 1h si infiltration
            def viol(d): return (torch.abs(q12z * d) >= cin * t1) | (torch.abs((q23z + q2s) * d) >= cin * t2)
            v0 = viol(dtc0)
            # bloc 1954 : dtcTemp = min des dVal non nuls, plancher fdtcmin, quantifié.
            # Dénominateurs SÉCURISÉS (|q|→1 quand nul) : le where sélectionne 0, mais
            # autograd dérive AUSSI la branche non choisie → diviser par 0 y mettrait
            # un gradient NaN. Forward inchangé.
            zr = torch.zeros_like(t1)
            aq12 = torch.abs(q12z)
            dVal1 = torch.where((t1 != 0) & (q12z != 0), cin * t1 / torch.where(aq12 > 0, aq12, one), zr)
            dq2 = q23z + q2s; adq2 = torch.abs(dq2)
            dVal2 = torch.where((t2 != 0) & (dq2 != 0), cin * t2 / torch.where(adq2 > 0, adq2, one), zr)
            both = (dVal1 != 0) & (dVal2 != 0)
            dtcTemp = torch.where(both, torch.minimum(dVal1, dVal2), torch.where(dVal1 != 0, dVal1, dVal2))
            nonzero = dtcTemp != 0
            dtcTemp_c = torch.where(dtcTemp < fdtcmin, torch.full_like(dtcTemp, fdtcmin), dtcTemp)
            iVal = torch.floor(DT_H / torch.clamp(dtcTemp_c, min=fdtcmin))
            even = (iVal % 2.0 == 0.0)
            dtcTemp_q = torch.minimum(dtc0, DT_H / torch.where(even, iVal + 2.0, iVal + 1.0))
            bDtcMod = v0 & nonzero
            # bloc 2022 : échelle discrète {pas/48, pas/288, pas/1152} si Courant violé
            l1 = viol(dtc0)
            dtc_l = torch.where(l1, torch.full_like(dtc0, DT_H / 48.0), dtc0)
            l2 = l1 & viol(torch.full_like(dtc0, DT_H / 48.0))
            dtc_l = torch.where(l2, torch.full_like(dtc0, DT_H / 288.0), dtc_l)
            l3 = l2 & viol(torch.full_like(dtc0, DT_H / 288.0))
            dtc_l = torch.where(l3, torch.full_like(dtc0, DT_H / 1152.0), dtc_l)
            # l.2033 : if bDtcMod: dtc = min(dtc_ladder, dtcTemp_quantifié)
            dtc = torch.where(bDtcMod, torch.minimum(dtc_l, dtcTemp_q), dtc_l)
            dtc = torch.minimum(dtc, tr)                 # ne dépasse pas le temps restant
            active = (tr > 1e-7).to(dtc.dtype)
            dtc = dtc * active                           # nœuds finis : dtc=0
            # Le sous-pas est un choix NUMERIQUE (condition de Courant), pas une grandeur
            # physique : un solveur adaptatif ne derive pas son controleur de pas. Sans ce
            # detachement, le gradient passe par dtc = cin * theta / flux et explose avec
            # l'horizon (1e24 sur K_sat_1 en un an a 16 sous-pas, 2026-09-26). Opt-in par
            # MEANDRE_DTC_DETACHE=1 ; la valeur simulee est identique.
            if _DTC_DETACHE:
                dtc = dtc.detach()
            # ET BRUTE (C++ l.2036 : v_etr1 sans clamp) ; la négativité éventuelle
            # est refoulée depuis la couche du dessous (l.2118), PAS masquée.
            f1 = (pinf - qq12 - e1) / z1
            f2 = (qq12 - qq23 - e2 - q2) / z2
            f3 = (qq23 - q3 - q3_lat - e3) / z3
            if _SEMI_IMPLICITE or getattr(self, "semi_implicite", False):
                # EULER LINEAIREMENT IMPLICITE sur les echanges de Darcy entre couches
                # (2026-09-28). Le critere de Courant borne la taille des flux, pas leur
                # raideur : pres de l'equilibre et de la saturation, le flux est petit mais sa
                # derivee grande, et le pas explicite amplifie une perturbation jusqu'a cent
                # fois par jour (registre, R197). La simulation reste bornee par les
                # ecretages, pas sa derivee. On resout (I - dt A) d = dt f, ou A est la
                # jacobienne des echanges qq12 et qq23 par rapport aux teneurs, estimee par
                # differences finies et DETACHEE (methode de Rosenbrock a jacobienne
                # approchee, qui reste consistante). La ou dt A est petit, d = dt f : le
                # schema explicite du clone est retrouve.
                with torch.no_grad():
                    h = 1e-5
                    dk1 = (_K1(t1 + h) - k1) / h
                    dk2 = (_K2(t2 + h) - k2) / h
                    dk3 = (_K3(t3 + h) - k3) / h
                    dp1 = (_P1(t1 + h) - ps1) / h
                    dp2 = (_P2(t2 + h) - ps2) / h
                    dp3 = (_P3(t3 + h) - ps3) / h
                    g12 = 2.0 * (ps2 - ps1) / (z1 + z2) + 1.0
                    g23 = 2.0 * (ps3 - ps2) / (z2 + z3) + 1.0
                    c12 = 2.0 / (z1 + z2)
                    c23 = 2.0 / (z2 + z3)
                    if _top:
                        # Echange 2-3 au sommet de la couche 3 : succion, conductivite et distance de l'interface.
                        dk3 = (_K3i(t3 + h) - k3i) / h
                        dp3 = (_P3i(t3 + h) - ps3i) / h
                        g23 = (ps3i - ps2) / _d23 + 1.0
                        c23 = 1.0 / _d23
                    k3w = k3i if _top else k3
                    # Derivees de la conductivite d'interface par rapport a celle de chaque couche.
                    if _rule == "harmonic":
                        _s12 = torch.clamp(k1 + k2, min=1e-30) ** 2; _s23 = torch.clamp(k2 + k3w, min=1e-30) ** 2
                        w12_1 = 2.0 * k2 * k2 / _s12; w12_2 = 2.0 * k1 * k1 / _s12
                        w23_2 = 2.0 * k3w * k3w / _s23; w23_3 = 2.0 * k2 * k2 / _s23
                    elif _rule == "geometric":
                        w12_1 = 0.5 * k12 / torch.clamp(k1, min=1e-30); w12_2 = 0.5 * k12 / torch.clamp(k2, min=1e-30)
                        w23_2 = 0.5 * k23 / torch.clamp(k2, min=1e-30); w23_3 = 0.5 * k23 / torch.clamp(k3w, min=1e-30)
                    elif not _path:
                        w12_1 = (k1 >= k2).to(t1.dtype); w12_2 = 1.0 - w12_1
                        w23_2 = (k2 >= k3w).to(t1.dtype); w23_3 = 1.0 - w23_2
                    if _path:
                        # La conductivité d'interface dépend des succions des deux nœuds, non de leurs conductivités : ses dérivées par la règle de Leibniz.
                        s12_1, s12_2 = suction_path_slopes(ps1, ps2, k1, k2, k12, _KS1, _KS2, z1, z2, dk1, dk2, dp1, dp2)
                        s23_2, s23_3 = suction_path_slopes(ps2, ps3, k2, k3, k23, _KS2, _KS3, z2, z3, dk2, dk3, dp2, dp3)
                        a12_1 = s12_1 * g12 - k12 * c12 * dp1
                        a12_2 = s12_2 * g12 + k12 * c12 * dp2
                        a23_2 = s23_2 * g23 - k23 * c23 * dp2
                        a23_3 = s23_3 * g23 + k23 * c23 * dp3
                    else:
                        a12_1 = w12_1 * dk1 * g12 - k12 * c12 * dp1
                        a12_2 = w12_2 * dk2 * g12 + k12 * c12 * dp2
                        a23_2 = w23_2 * dk2 * g23 - k23 * c23 * dp2
                        a23_3 = w23_3 * dk3 * g23 + k23 * c23 * dp3
                    A = torch.zeros(t1.shape[0], 3, 3, dtype=t1.dtype, device=t1.device)
                    A[:, 0, 0] = -a12_1 / z1
                    A[:, 0, 1] = -a12_2 / z1
                    A[:, 1, 0] = a12_1 / z2
                    A[:, 1, 1] = (a12_2 - a23_2) / z2
                    A[:, 1, 2] = -a23_3 / z2
                    A[:, 2, 1] = a23_2 / z3
                    A[:, 2, 2] = a23_3 / z3
                    if _implicit_out:
                        # Derivee de chaque sortie par rapport a la teneur en eau de sa couche, par la meme difference finie.
                        dq2 = (_outflows(t2 + h, t3, _K2(t2 + h), k3)[0] - q2) / h
                        _o3 = _outflows(t2, t3 + h, k2, _K3(t3 + h))
                        dq3l = (_o3[1] - q3_lat) / h
                        dq3p = (_o3[2] - q3) / h
                        A[:, 1, 1] = A[:, 1, 1] - dq2 / z2
                        A[:, 2, 2] = A[:, 2, 2] - (dq3l + dq3p) / z3
                    A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
                    M = torch.eye(3, dtype=t1.dtype, device=t1.device).expand_as(A) - dtc.detach()[:, None, None] * A
                    Minv = torch.linalg.inv(M)
                ff = torch.stack([f1, f2, f3], dim=1) * dtc[:, None]
                d = torch.bmm(Minv, ff[:, :, None])[:, :, 0]
                t1 = t1 + d[:, 0]
                t2 = t2 + d[:, 1]
                t3 = t3 + d[:, 2]
                if _implicit_out:
                    # Sorties comptees au point linearise, q + (dq / dtheta) d : exactement ce que le pas a retire a la couche, bilan ferme.
                    q2 = q2 + dq2 * d[:, 1]
                    q3_lat = q3_lat + dq3l * d[:, 2]
                    q3 = q3 + dq3p * d[:, 2]
            else:
                t1 = t1 + dtc * f1
                t2 = t2 + dtc * f2
                t3 = t3 + dtc * f3
            # cascade SATURATION fidèle C++ (l.2046-2116) : on REMPLIT d'abord la
            # capacité disponible (refoulement bas→haut PUIS redistribution
            # haut→bas) ; seul l'excès quand le profil est plein déborde en
            # ruissellement. surplus=0 hors débordement → blocs applicables tels quels.
            zr = torch.zeros_like(t1)
            # bloc A : couche 3 sature → vers 2
            s = torch.clamp(t3 - ths3, min=0.0); s = _cd(s); t2 = t2 + s * z3 / z2; t3 = t3 - s
            # bloc B : couche 2 sature ET 3 a de la place → vers 3 (re-refoule si 3 sature)
            doB = (t2 > ths2) & (t3 < ths3)
            s = torch.where(doB, t2 - ths2, zr) * z2; s = _cd(s); t3 = t3 + s / z3; t2 = torch.where(doB, ths2, t2)
            s = torch.clamp(t3 - ths3, min=0.0); s = _cd(s); t2 = t2 + s * z3 / z2; t3 = t3 - s
            # bloc C : couche 2 sature → vers 1
            s = torch.clamp(t2 - ths2, min=0.0); s = _cd(s); t1 = t1 + s * z2 / z1; t2 = t2 - s
            # bloc D : couche 1 sature ET place en dessous → vers 2 (puis cascade)
            doD = (t1 > ths1) & ((t2 < ths2) | (t3 < ths3))
            s = torch.where(doD, t1 - ths1, zr) * z1; s = _cd(s); t2 = t2 + s / z2; t1 = torch.where(doD, ths1, t1)
            doDi = (t2 > ths2) & (t3 < ths3)
            s = torch.where(doDi, t2 - ths2, zr) * z2; s = _cd(s); t3 = t3 + s / z3; t2 = torch.where(doDi, ths2, t2)
            s = torch.clamp(t3 - ths3, min=0.0); s = _cd(s); t2 = t2 + s * z3 / z2; t3 = t3 - s
            s = torch.clamp(t2 - ths2, min=0.0); s = _cd(s); t1 = t1 + s * z2 / z1; t2 = t2 - s
            # bloc E : couche 1 encore sature → RUISSELLEMENT (l.2113)
            ov1 = _cd(torch.clamp(t1 - ths1, min=0.0)); t1 = t1 - ov1
            # NÉGATIVITÉ (l.2118-2158) : refoule depuis la couche du dessous
            neg1 = _cd(torch.clamp(-t1, min=0.0)); t1 = t1 + neg1; t2 = t2 - neg1 * z1 / z2
            neg2 = _cd(torch.clamp(-t2, min=0.0)); t2 = t2 + neg2; t3 = t3 - neg2 * z2 / z3
            t3 = torch.clamp(t3, min=0.0)
            lruis = lruis + ruis_rate * dtc + ov1 * z1
            lhyp = lhyp + (q2 + q3_lat) * dtc
            if trace_layer3:
                lateral3 = lateral3 + q3_lat * dtc
            lbase = lbase + q3 * dtc
            tr = torch.clamp(tr - dtc, min=0.0)
            if not self.static:                      # break = synchro GPU + graph-break
                if bool((tr <= 1e-7).all()):
                    break

        # CONSERVATION DE LA MASSE (bug trouvé le 2026-08-09). Le C++ boucle JUSQU'À
        # tr=0 (while, onde TriCoucheOct97) ; le clone plafonne à n_substep itérations
        # pour le GPU. Quand le gel/la crue force l'échelle de Courant à DT_H/1152, un
        # jour exige ~1152 sous-pas : le plafond (48) tombait après ~1 h de journée et
        # le temps restant DISPARAISSAIT avec sa pluie — fuite mesurée de 210 mm/an
        # (21 % de P) sur OUTV, concentrée en mars-avril et oct-déc, nulle l'été.
        # L'eau du temps non traité RUISSELLE, NETTE de l'évapotranspiration de ce même
        # temps (l'ETR du jour est comptée en entier par le module d'ET en amont : sans
        # cette déduction le bilan sur-corrige exactement de l'ETR non prélevée, mesuré
        # +199 mm/an). Ces situations sont celles du sol gelé ou saturé, où le C++
        # produit lui aussi du ruissellement.
        # Fermeture EXACTE en deux écritures, comme si le C++ avait continué sa boucle :
        # (1) la pluie du temps restant ruisselle (sol gelé/saturé) ; (2) l'évapo-
        # transpiration du temps restant est RETIRÉE DU STOCK — le module d'ET la
        # déclare en entier au bilan, mais la boucle plafonnée ne la prélevait qu'au
        # prorata du temps traité : l'eau « évaporée » restait dans le sol et
        # ressortait plus tard en débordement (sur-correction mesurée +199 puis +130
        # mm/an avec les fermetures naïves). Négativité refoulée comme dans la boucle.
        lruis = lruis + prec * tr
        t1 = t1 - e1 * tr / z1
        t2 = t2 - e2 * tr / z2
        t3 = t3 - e3 * tr / z3
        neg1 = torch.clamp(-t1, min=0.0); t1 = t1 + neg1; t2 = t2 - neg1 * z1 / z2
        neg2 = torch.clamp(-t2, min=0.0); t2 = t2 + neg2; t3 = t3 - neg2 * z2 / z3
        t3 = torch.clamp(t3, min=0.0)

        # ── CalculeUHRH (l.820) : production avec split occupation du sol ──
        # leau = (pluie − ET) sur fraction EAU ; lprec = pluie sur IMPERMÉABLE
        # fractions eau/imperméable : apport TOTAL (le ruissellement avant le sol ne les concerne pas)
        lprec = (apport_total_mm / 1000.0)               # m (pluie totale du pas)
        # etp_water_mm : demande propre a l'eau libre (column.open_water_demand = reference) ; absente, celle de la vegetation.
        leau = torch.clamp((apport_total_mm - (etp_mm if etp_water_mm is None else etp_water_mm)) / 1000.0, min=0.0)
        # le ruissellement pris avant le sol s'ajoute au ruissellement de la fraction sol
        # perméable (fsa), avant pondération.
        lruis = lruis + runoff_before_soil / 1000.0           # m
        prod_surf = lruis * fsa + leau * fse + lprec * fsi      # m
        prod_hypo = lhyp * fsa
        prod_base = lbase * fsa
        recharge = coef_rech * (prod_hypo + prod_base)
        prod_hypo = prod_hypo - prod_hypo * coef_rech
        prod_base = prod_base - prod_base * coef_rech

        # Fraction de la journee que la boucle n'a PAS traitee, faute d'iterations. Sa
        # pluie ruisselle et son evapotranspiration est retiree du stock, mais ni le
        # drainage profond ni l'hypodermique de ce temps ne sont accumules : la recharge
        # y est donc perdue au profit du ruissellement. Expose pour que cette perte se
        # mesure par mois au lieu de se deduire.
        diag = dict(pinf=pinf, ruis_hortonien=ruis_rate * DT_H * 1000.0,
                    sat_t1=(t1 / (ths1 + eps)),
                    temps_non_traite=tr / DT_H,
                    # Evaporation de la fraction EAU (2026-10-02) : l'eau libre perd
                    # min(apport, ETP), puisque seul l'excedent ruisselle. Perte reelle,
                    # jamais publiee : sans elle l'audit de bilan lit +1,5 % en Outaouais.
                    evap_eau_mm=(lprec - leau) * fse * 1000.0,
                    ruiss_eau_mm=leau * fse * 1000.0,
                    # Ruissellement des processus declares (« runoff »), mm sur le troncon : les lacs
                    # hors reseau le laissent passer (2026-11-04, R492).
                    ruiss_declare_mm=_r_decl_out * fsa)
        if trace_layer3:
            # Flux latéral de L3 sortant du sol, pondéré par l'aire perméable.
            diag["layer3_lateral"] = lateral3 * fsa * (1 - coef_rech) * 1000.0
        return (torch.clamp(prod_surf, min=0.0) * 1000.0,      # mm
                torch.clamp(prod_hypo, min=0.0) * 1000.0,
                torch.clamp(prod_base, min=0.0) * 1000.0,
                recharge * 1000.0, (t1, t2, t3), diag)


def make_params(texture1="silt_loam", texture2="loam", texture3="loam", slope=0.04,
                fsa=0.90, fse=0.05, fsi=0.05, krec=KREC_DEFAULT, cin=CIN_DEFAULT,
                coef_recharge=0.0, device="cpu"):
    """Paramètres par nœud (scalaires broadcastables). b=1/lambda, omegpi+spline."""
    def T(x): return torch.tensor(float(x), device=device)
    tx = [SOIL_TEXTURES[texture1], SOIL_TEXTURES[texture2], SOIL_TEXTURES[texture3]]
    z = EPAISSEUR; p = {}
    for i, t in enumerate(tx, start=1):
        b = 1.0 / t["lam"]
        omegpi = (1.0 + 2.0 * b) / (2.0 + 2.0 * b)
        # spline -mm(omega-nn)(omega-1) raccordée C1 en omegpi à psis·omega^-b
        psi_i = t["psis"] * omegpi ** (-b)            # psi à omegpi (branche puissance)
        dpsi_i = -t["psis"] * b * omegpi ** (-b - 1.0)  # dpsi/domega à omegpi
        A = omegpi
        # spline psi = -mm(omega-nn)(omega-1), raccord C1 en omegpi (valeur+pente).
        # Résolution analytique (voir dérivation) : r = psi_i/dpsi_i
        r = psi_i / dpsi_i
        nn_v = (A * A - A - 2.0 * r * A + r) / (A - 1.0 - r)
        mm_v = -dpsi_i / (2.0 * A - nn_v - 1.0)
        p[f"z{i}"] = T(z[i-1]); p[f"thetas{i}"] = T(t["thetas"]); p[f"ks{i}"] = T(t["ks"])
        p[f"b{i}"] = T(b); p[f"psis{i}"] = T(t["psis"]); p[f"omegpi{i}"] = T(omegpi)
        p[f"mm{i}"] = T(mm_v); p[f"nn{i}"] = T(nn_v)
    p["slope"] = T(slope); p["krec"] = T(krec); p["cin"] = T(cin)
    p["fsa"] = T(fsa); p["fse"] = T(fse); p["fsi"] = T(fsi); p["coef_recharge"] = T(coef_recharge)
    return p
