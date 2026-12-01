"""Cas fabriqués du banc du lit de la rivière (tests/test_river_bed.py) : partagés entre le banc et le script qui a figé leurs sorties avec le code d'avant le lit (commit 700352d, tests/data/river_bed_reference.npz)."""
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.vertical import soil_processes
from meandre.vertical.hydrostatic import table

D = torch.float64
RAIN = [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0]
N_SLICES = 6


def f(x, n=1):
    return torch.full((n,), float(x), dtype=D)


def slice_params(n=1):
    """Sol à six tranches d'un loam limoneux (Carsel et Parrish 1988 : theta_r 0,067, alpha 2,0 1/m, n 1,41), Z2 0,8 m, Z3 1,2 m, versant de 241 m, facteur de versant 6."""
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).clone().expand(n).clone() if p[k].numel() == 1 else p[k].to(D)
    p.update(thetas1=f(0.50, n), thetas3=f(0.45, n), ks1=f(0.43 / 24, n), ks3=f(0.6 / 24, n), z2=f(0.8, n), z3=f(1.2, n), hillslope_length_m=f(241.0, n))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = f(1.41, n), f(0.067, n), f(2.0, n)
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 6.0}),))
    return p


def run_slices(p, days, t1, s, etr_slice_mm=0.2, etr1_mm=1.0, substeps=64):
    """Rend la liste des sorties journalières (prod_surf, prod_hypo, prod_base, theta1, tranches)."""
    m = ds.DeepSliceSoil(N_SLICES, substeps)
    out = []
    n = t1.shape[0]
    for r in days:
        es = torch.full((n, N_SLICES), etr_slice_mm, dtype=D)
        ps_, ph, pb, _, t1, s, _ = m(t1, s, f(r, n), f(3.0, n), f(0.0, n), f(0.0, n), p, f(etr1_mm, n), es)
        out.append((ps_, ph, pb, t1, s))
    return out


def slice_case():
    p = slice_params()
    t1, s = f(0.30), torch.linspace(0.20, 0.44, N_SLICES, dtype=D)[None, :]
    out = run_slices(p, RAIN, t1, s)
    return torch.stack([torch.cat([o[0], o[1], o[2], o[3], o[4][0]]) for o in out])


def layer_params():
    """Trois couches du clone, écoulement latéral de Dupuit déclaré sur les couches 2 et 3 (épaisseur saturée au-dessus de la capacité au champ)."""
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).clone()
    p.update(z2=f(0.8), z3=f(1.2), hillslope_length_m=f(241.0), hillslope_length_checked=True, thetacc2=f(0.30), thetacc3=f(0.30))
    procs = tuple(soil_processes.SoilProcess(layer=i, kind="lateral", form="BASE_DUPUIT", params={"factor": 6.0}) for i in (2, 3))
    p["soil_profile"] = soil_processes.SoilProfile(processes=procs)
    return p


def layer_case():
    p = layer_params()
    m = bv.BV3C2Clone(n_substep=48)
    t1, t2, t3 = f(0.30), f(0.38), f(0.42)
    rows = []
    for r in RAIN:
        ps_, ph, pb, _, (t1, t2, t3), _ = m(t1, t2, t3, f(r), f(3.0), f(0.0), f(0.0), p, etr1_mm=f(1.0), etr2_mm=f(0.5), etr3_mm=f(0.5))
        rows.append(torch.cat([ps_, ph, pb, t1, t2, t3]))
    return torch.stack(rows)


def table_case():
    z, ths, thr, alpha, n, ks = f(1.0), f(0.371), f(0.05), f(1.5), f(2.01), f(0.39 / 24)
    return torch.cat(table(z, ths, thr, alpha, n, ks) + table(z, ths, thr, alpha, n, ks, decay_length=f(0.7)), 1)
