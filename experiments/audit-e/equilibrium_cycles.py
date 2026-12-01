"""Départ à l'équilibre face au stock lent du sol à tranches (audit du 2026-12-01, mineur e).

Le départ à l'équilibre (`HydroModel._equilibrium_start`) rejoue l'année 2000 jusqu'à ce que l'eau du sol varie de moins de 1 mm par cycle en moyenne sur les tronçons, 50 cycles au plus. Ce banc rejoue un même cycle annuel sur une colonne de sol à six tranches (profil de 9 m, versant de 241 m, pente 5,6 %, facteur de versant 100 et 1 000, lit à 0,8 m, textures de Carsel et Parrish 1988, schéma de Newton à 32 sous-pas), depuis 0,9 de la porosité, et mesure par cycle la variation du stock, le rapport de deux variations successives (taux de convergence r, sur les derniers cycles), le premier cycle sous la tolérance et la distance restante à l'équilibre estimée par la série géométrique, Δ r / (1 − r). Il compare enfin une extrapolation d'Aitken du stock, faite sur les cycles 1 à 3, à cette limite estimée. Un cycle coûte environ deux minutes sur le poste (0,36 s par jour pour huit colonnes).

Cycle annuel fabriqué : 1 000 mm de pluie, un jour sur trois, et une demande évaporatoire sinusoïdale de 0 à 4 mm/j (maximum le 1er juillet), retirée à la couche 1 et aux deux premières tranches au prorata de l'épaisseur, dans la limite de l'eau au-dessus de la teneur résiduelle.
"""
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MEANDRE_K_ENTRE_COUCHES"] = "harmonic"
os.environ["MEANDRE_TRANCHES_SCHEMA_SATURATION"] = "newton"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.vertical import soil_processes

torch.set_num_threads(4)
D = torch.float64
N = 6
TEX = {"sandy_loam": (0.065, 0.41, 7.5, 1.89, 1.06), "loam": (0.078, 0.43, 3.6, 1.56, 0.25), "silt_loam": (0.067, 0.45, 2.0, 1.41, 0.108), "clay": (0.068, 0.38, 0.8, 1.09, 0.048)}
CASES = [(t, f) for f in (100.0, 1000.0) for t in TEX]


def params():
    n = len(CASES)
    T = lambda v: torch.tensor(v, dtype=D)
    tex = [TEX[t] for t, _ in CASES]
    thr, ths, al, nn, ks = (T([x[i] for x in tex]) for i in range(5))
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1)[:1].expand(n).clone()
    z1, z2, depth = torch.full((n,), 0.15, dtype=D), torch.full((n,), 0.7, dtype=D), torch.full((n,), 9.0, dtype=D)
    p.update(z1=z1, thetas1=ths, thetas3=ths, ks1=ks / 24, ks3=ks / 24, z2=z2, z3=depth - z1 - z2, hillslope_length_m=torch.full((n,), 241.0, dtype=D), slope=torch.full((n,), 0.056, dtype=D), fsa=torch.ones(n, dtype=D), fse=torch.zeros(n, dtype=D), fsi=torch.zeros(n, dtype=D), coef_recharge=torch.zeros(n, dtype=D), river_bed_depth_m=torch.full((n,), 0.8, dtype=D))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = nn, thr, al
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": T([f for _, f in CASES])}),))
    return p


def storage(p, t1, s):
    dz = (p["z2"] + p["z3"]) / N
    return 1000.0 * (t1 * p["z1"] + (s * dz[:, None]).sum(1))


def cycle(m, p, t1, s):
    n = t1.shape[0]
    dz = (p["z2"] + p["z3"]) / N
    out = torch.zeros(n, dtype=D)
    for day in range(365):
        rain = 3.0 * 1000.0 / 365.0 if day % 3 == 0 else 0.0
        demand = max(0.0, 4.0 * math.sin(math.pi * (day - 90) / 185.0)) if 90 <= day <= 275 else 0.0
        # Demande repartie sur la couche 1 et les deux premieres tranches, au prorata de l'epaisseur, bornee par l'eau disponible.
        depth = p["z1"] + 2 * dz
        avail1 = torch.clamp(t1 - p["theta_r1"], min=0.0) * p["z1"] * 1000.0
        e1 = torch.minimum(demand * p["z1"] / depth, avail1)
        es = torch.zeros(n, N, dtype=D)
        for j in range(2):
            es[:, j] = torch.minimum(demand * dz / depth, torch.clamp(s[:, j] - p["theta_r3"], min=0.0) * dz * 1000.0)
        F = lambda x: torch.full((n,), float(x), dtype=D)
        with torch.no_grad():
            ps_, ph, pb, _, t1, s, _ = m(t1, s, F(rain), F(demand), F(0.0), F(0.0), p, e1, es)
        out = out + ps_ + ph + pb
    return t1, s, out


def main(n_cycles=12, tolerance=1.0):
    p = params()
    m = ds.DeepSliceSoil(N, 32)
    n = len(CASES)
    t1 = 0.9 * p["thetas1"].clone()
    s = (0.9 * p["thetas3"])[:, None].expand(n, N).clone()
    history = [storage(p, t1, s)]
    states = [(t1, s)]
    start = time.time()
    for k in range(n_cycles):
        t1, s, out = cycle(m, p, t1, s)
        history.append(storage(p, t1, s))
        states.append((t1, s))
        print(f"cycle {k + 1} : {time.time() - start:.0f} s, variation moyenne {float((history[-1] - history[-2]).abs().mean()):.2f} mm", flush=True)
    H = torch.stack(history)
    dH = H[1:] - H[:-1]
    k = n_cycles - 1
    print("cas ; stock depart (mm) ; variation aux cycles 1, 5, dernier (mm) ; r (deux derniers cycles) ; premier cycle sous 1 mm ; distance restante estimee (mm) ; temps de vidange equivalent (ans) ; Aitken (cycles 1-3) moins limite estimee (mm)")
    for i, (tex, f) in enumerate(CASES):
        below = [j + 1 for j in range(n_cycles) if abs(float(dH[j, i])) < tolerance]
        r = float(dH[k, i] / dH[k - 1, i]) if abs(float(dH[k - 1, i])) > 1e-9 else float("nan")
        remaining = float(dH[k, i]) * r / (1.0 - r) if 0.0 < r < 1.0 else float("nan")
        limit = float(H[-1, i]) + remaining
        x0, x1, x2 = H[1, i], H[2, i], H[3, i]
        denom = float(x2 - 2 * x1 + x0)
        aitken = float(x2 - (x2 - x1) ** 2 / denom) if abs(denom) > 1e-9 else float(x2)
        tau = -1.0 / math.log(r) if 0.0 < r < 1.0 else float("nan")
        print(f"{tex}, f={f:.0f} ; {float(H[0, i]):.0f} ; {float(dH[0, i]):.1f}, {float(dH[4, i]):.1f}, {float(dH[k, i]):.2f} ; {r:.3f} ; {below[0] if below else '>' + str(n_cycles)} ; {remaining:.0f} ; {tau:.1f} ; {aitken - limit:.0f}", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
