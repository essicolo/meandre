"""Étalement d'une onde par le routage travel_time comparé à la diffusion de Muskingum-Cunge des mêmes tronçons (audit du 2026-12-01, mineur b).

Le schéma travel_time est un réservoir linéaire par tronçon, Q(t) = (1 − g) entrée(t) + g Q(t−1), g = τ / (1 + τ), un pas par jour : la réponse impulsionnelle d'un tronçon est géométrique, de moyenne τ et de variance τ (1 + τ) jours². Muskingum-Cunge reproduit la diffusion de l'onde, D = Q / (2 B S₀) (m²/s), qui ajoute au temps d'arrivée la variance 2 D L / c³ par tronçon de longueur L. Les longueurs et les altitudes sont celles de troncon.trl de chaque plateforme (pour une rivière, la cinquième colonne est la longueur et la sixième une altitude, décroissante vers l'aval ; la pente du tronçon est la différence d'altitude avec le tronçon aval sur sa longueur, au moins 1e-4) ; la largeur est la largeur à pleins bords de Bieger et al. (2015), W = 2,70 A^0,352 (m, A en km²), qui surestime la largeur au module et sous-estime donc la diffusion ; le débit est le module (écoulement spécifique annuel × aire drainée cumulée) et dix fois le module pour une crue ; la célérité est celle de la recette, 0,7 m/s.

Sortie : par territoire, médianes par tronçon de l'écart-type du temps d'arrivée ajouté par chaque schéma, et pour le plus long chemin vers l'exutoire, écart-type cumulé des deux schémas.
"""
import sys
from pathlib import Path

import numpy as np

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths

CELERITY = 0.7
RUNOFF_M_PER_YEAR = 0.6
ROOT = Path(paths.PLATFORMS_ROOT) / "LN24HA"


def territory(name):
    reaches = _parse_reach(ROOT / f"{name}_LN24HA_2020" / "physitel" / "troncon.trl")
    rivers = [r for r in reaches if r["type"] == 1]
    return reaches, rivers


def main(names):
    print("territoire ; tronçons ; sd cascade par tronçon (h) ; sd Muskingum-Cunge module (h) ; sd MC crue x10 (h) ; plus long chemin : n tronçons, retard (j), sd cascade (j), sd MC module (j), sd MC crue (j)")
    for name in names:
        reaches, _ = territory(name)
        by_id = {r["id"]: r for r in reaches}
        # aire drainée cumulée, lue dans la base du territoire (node_id = identifiant du tronçon)
        import duckdb
        con = duckdb.connect(f"D:/meandre-data/quebec/{name.lower()}.duckdb", read_only=True)
        nodes = con.execute("select n.node_id, t.area_km2_physical from nodes n join territorial t using (node_idx)").fetchnumpy()
        area = dict(zip(nodes["node_id"].astype(int), nodes["area_km2_physical"].astype(float)))
        raw = [l.split() for l in (ROOT / f"{name}_LN24HA_2020" / "physitel" / "troncon.trl").read_text(encoding="latin-1").splitlines()[3:] if l.strip()]
        elevation = {int(t[0]): float(t[5]) for t in raw if t[1] == "1"}
        var_c, var_m, var_f, tau_d = {}, {}, {}, {}
        for r in reaches:
            if r["type"] != 1 or r["id"] not in area:
                continue
            L = float(r["length_m"])
            ds = by_id.get(r["downstream_id"])
            S = max((elevation[r["id"]] - elevation[ds["id"]]) / L, 1e-4) if (ds is not None and ds["id"] in elevation) else 1e-3
            B = 2.70 * area[r["id"]] ** 0.352
            q = RUNOFF_M_PER_YEAR * area[r["id"]] * 1e6 / (365.25 * 86400)
            tau = L / CELERITY / 86400.0
            tau_d[r["id"]] = tau
            var_c[r["id"]] = tau * (1.0 + tau)
            for store, factor in ((var_m, 1.0), (var_f, 10.0)):
                D = factor * q / (2.0 * B * S)
                store[r["id"]] = 2.0 * D * L / CELERITY ** 3 / 86400.0 ** 2
        ids = list(var_c)
        sd = lambda d: np.median(np.sqrt([d[i] for i in ids])) * 24.0
        # plus long chemin : remonter de chaque tronçon vers l'aval
        best = None
        for i in ids:
            n, t, vc, vm, vf, j, seen = 0, 0.0, 0.0, 0.0, 0.0, i, set()
            while j in var_c and j not in seen:
                seen.add(j)
                n += 1
                t += tau_d[j]
                vc += var_c[j]
                vm += var_m[j]
                vf += var_f[j]
                j = by_id[j].get("downstream_id")
            if best is None or t > best[1]:
                best = (n, t, vc, vm, vf)
        n, t, vc, vm, vf = best
        print(f"{name} ; {len(ids)} ; {sd(var_c):.2f} ; {sd(var_m):.2f} ; {sd(var_f):.2f} ; {n}, {t:.2f}, {np.sqrt(vc):.2f}, {np.sqrt(vm):.2f}, {np.sqrt(vf):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["OUTV", "SLSO", "GASP", "MONT", "SAGU", "ABIT"])
