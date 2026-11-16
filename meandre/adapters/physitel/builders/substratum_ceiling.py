"""Plafond de percolation par la physique, par tronçon : conductivité du matériau sous le sol.

Sous la couche 3, l'eau traverse le dépôt meuble, ou le roc sous un dépôt d'un mètre ou moins ; sous
gradient unitaire, le flux maximal vaut la conductivité hydraulique à saturation du matériau. Par
tronçon, la conductivité effective est la moyenne géométrique des matériaux, pondérée par leur
surface (estimateur usuel d'un milieu hétérogène). Les parts viennent de la carte écoforestière
(`deposit_materials`), puis des groupes de perméabilité SIGEOM sur la surface qu'elle ne couvre pas,
puis du matériau de repli. Les conductivités sont déclarées dans un fichier TOML, aucune ici.

    python -m meandre.adapters.physitel.builders.substratum_ceiling experiments/percolation-physique/conductivites.toml
"""
import sys
import tomllib

import numpy as np
import pandas as pd

from meandre.utils import paths as _paths

AUX = f"{_paths.DERIVED_ROOT}/auxiliaires"
MATERIALS = f"{AUX}/materiaux-ecoforestier-troncons.parquet"
SIGEOM = f"{AUX}/depots-sigeom-troncons.parquet"
OUTPUT = f"{AUX}/plafond-materiaux-troncons.parquet"
SIGEOM_GROUPS = ("tres_permeable", "permeable", "moyennement_permeable", "peu_permeable", "tres_peu_permeable", "roc")


def ceilings(conductivities: dict) -> pd.DataFrame:
    k = conductivities["conductivity_m_per_s"]
    ks = conductivities["sigeom_m_per_s"]
    k_default = k[conductivities["fallback"]["default"]]
    m = pd.read_parquet(MATERIALS)
    s = pd.read_parquet(SIGEOM).rename(columns={f"depot_{g}": g for g in SIGEOM_GROUPS})
    d = m.merge(s[["region", "troncon", *SIGEOM_GROUPS]].rename(columns={g: f"sig_{g}" for g in SIGEOM_GROUPS}), on=["region", "troncon"], how="left")
    names = [n for n in k if n in m.columns]
    # Sous un dépôt mince, c'est le roc qui reçoit l'eau : la part mince passe au roc.
    # Le roc affleurant est aussi marqué mince : on ne compte ici que les dépôts minces.
    thin = (d["mince_sur_roc"] - d["roc"]).clip(0, None)
    deposit_total = d[names].drop(columns=["roc"]).sum(axis=1)
    thin_scale = np.where(deposit_total > 0, (deposit_total - thin).clip(0, None) / deposit_total, 1.0)
    log_sum = np.zeros(len(d))
    weight = np.zeros(len(d))
    for n in names:
        share = d[n].to_numpy() * (1.0 if n == "roc" else thin_scale)
        log_sum += share * np.log(k[n])
        weight += share
    log_sum += thin.to_numpy() * np.log(k["roc"])
    weight += thin.to_numpy()
    # Surface que la carte écoforestière ne couvre pas : SIGEOM dans la même proportion que sur le tronçon.
    rest = (1.0 - d["couverture"]).clip(0, 1).to_numpy()
    sig = d[[f"sig_{g}" for g in SIGEOM_GROUPS]].fillna(0.0).to_numpy()
    sig_total = sig.sum(axis=1)
    sig_part = np.minimum(sig_total, rest)
    for j, g in enumerate(SIGEOM_GROUPS):
        share = np.where(sig_total > 0, sig[:, j] / np.where(sig_total > 0, sig_total, 1.0), 0.0) * sig_part
        log_sum += share * np.log(ks[g])
        weight += share
    leftover = (1.0 - weight).clip(0, None)
    log_sum += leftover * np.log(k_default)
    weight += leftover
    k_eff = np.exp(log_sum / weight)
    out = d[["region", "troncon"]].copy()
    out["conductivite_m_s"] = k_eff
    out["plafond_mm_j"] = k_eff * 86400.0 * 1000.0
    out["part_carte"] = (1.0 - leftover).clip(0, 1)
    return out


def main(path):
    with open(path, "rb") as f:
        conductivities = tomllib.load(f)
    out = ceilings(conductivities)
    out.to_parquet(OUTPUT, index=False)
    q = out.plafond_mm_j.quantile([0.1, 0.5, 0.9])
    print(f"{len(out)} tronçons | plafond médian {q[0.5]:.2f} mm/j, 10e-90e centiles {q[0.1]:.3f}-{q[0.9]:.1f} mm/j | part de surface cartographiée {out.part_carte.mean():.2f} -> {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
