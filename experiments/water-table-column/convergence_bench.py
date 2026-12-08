"""Convergence de l'écoulement latéral de la colonne de versant (zone saturée de Boussinesq) avec le nombre de positions, contre une référence indépendante.

Versant plan de largeur uniforme, base du dépôt parallèle à la surface à la profondeur D, rivière à la profondeur du chenal sous la berge. La recharge est posée directement dans la zone saturée, si bien que seul l'écoulement latéral est éprouvé. La référence résout l'équation de Boussinesq en volumes finis explicites sur des mailles de 1 m, au pas de 0,005 jour, transmissivité prise à l'amont, nappe plafonnée à la base des racines (l'excès sort en surface, comme le débordement de la colonne).

Grandeurs comparées, par jour : débit souterrain à la rivière, débordement en surface, part du versant où la zone saturée atteint la base des racines, profondeur de la nappe à 10 %, 50 % et 90 % de la longueur.

Usage : convergence_bench.py <sweep|implicit> [sortie.npz]
"""
import os
import sys
import time

import numpy as np
import torch

from meandre.vertical.hillslope_column import HillslopeColumn, HillslopeConfig, uniform_params

L, D, ZR, K, PHI, CD = 240.0, 6.0, 0.5, 4e-6 * 86400, 0.03, 0.9
SLOPES = (0.005, 0.05, 0.15)

SUBSTEPS = tuple(int(x) for x in os.environ.get("BANC_SOUSPAS", "1,24").split(","))
RATIO = float(os.environ.get("BANC_RAISON", "1"))  # raison géométrique des parts, de la rivière à la crête ; 1 = parts égales
POSITIONS = tuple(int(x) for x in os.environ.get("BANC_POSITIONS", "2,4,8,16,32,64").split(","))


def forcing(days=400, spin=1.0):
    """Recharge journalière, mm/j : 60 jours de 4 mm/j, 120 jours secs, trois orages de 30 mm à 10 jours d'intervalle, puis sec."""
    r = np.zeros(days)
    r[:60] = 4.0
    for d in (180, 190, 200):
        r[d] = 30.0
    return r


def reference(slope, recharge, h0, cells=240, dt=0.005):
    dx = L / cells
    x = (np.arange(cells) + 0.5) * dx
    base = x * slope - D
    hmax = D - ZR
    h = h0(x).copy()
    steps = int(round(1.0 / dt))
    out = {k: [] for k in ("q", "spill", "full", "depth")}
    river = -CD
    for r in recharge:
        q_day = spill_day = 0.0
        for _ in range(steps):
            head = base + h
            # flux vers la rivière à travers chaque face, par mètre de largeur, m²/j ; face 0 = rivière
            down = np.concatenate([[river], head[:-1]])
            dist = np.concatenate([[0.5 * dx], np.full(cells - 1, dx)])
            grad = (head - down) / dist
            up_thick = np.where(grad > 0, h, np.concatenate([[max(river - (0 - D), 0.0)], h[:-1]]))
            flux = K * up_thick * grad  # positif vers la rivière
            flux[0] = max(flux[0], 0.0)  # la rivière ne réalimente pas le versant, comme dans la colonne
            outflow = flux
            inflow = np.concatenate([flux[1:], [0.0]])
            h = h + dt * ((inflow - outflow) / dx + r / 1000.0) / PHI
            h = np.maximum(h, 0.0)
            excess = np.maximum(h - hmax, 0.0)
            h -= excess
            spill_day += (excess * PHI * dx).sum() * 1000.0 / L
            q_day += dt * flux[0] * 1000.0 / L
        out["q"].append(q_day)
        out["spill"].append(spill_day)
        out["full"].append(float((h >= hmax - 1e-3).mean()))
        out["depth"].append(np.interp([0.1 * L, 0.5 * L, 0.9 * L], x, D - h))
    return {k: np.array(v) for k, v in out.items()}


def shares(n_pos, ratio):
    w = ratio ** np.arange(n_pos)
    return tuple((w / w.sum()).tolist())


def column(slope, recharge, h0, n_pos, substeps, scheme, ratio=1.0):
    p = uniform_params(1, shares(n_pos, ratio), length_m=L, slope=slope, root_depth_m=ZR, profile_depth_m=D, thetas=0.4, theta_r=0.05, alpha=1.0, n=1.5, ks_vertical=K, ks_lateral=K, drainable_porosity=PHI, channel_depth_m=CD)
    col = HillslopeColumn(p, HillslopeConfig(substeps=substeps, lateral_scheme=scheme))
    centre = col.centre[0].numpy()
    st = col.initial_state(torch.tensor(D - h0(centre))[None, :])
    profile = st.profile_water.clone()
    dt = 1.0 / substeps
    zeros = torch.zeros_like(profile)
    out = {k: [] for k in ("q", "spill", "full", "depth")}
    for r in recharge:
        q_day = spill_day = 0.0
        for _ in range(substeps):
            profile = profile + r * dt
            profile, q = col._aquifer_lateral_step(profile, dt) if scheme == "sweep" else col._aquifer_implicit_step(profile, dt)
            excess = torch.clamp(profile - col.profile_saturated, min=0.0)
            profile = profile - excess
            q_day += float(q[0])
            spill_day += float((excess * p.fraction).sum())
        depth = col._depth(zeros, profile)[0].numpy()
        full = (profile >= col.profile_saturated - 1000.0 * PHI * 1e-3)[0].numpy()  # même tolérance que la référence, 1 mm d'épaisseur saturée
        out["q"].append(q_day)
        out["spill"].append(spill_day)
        out["full"].append(float((full * p.fraction[0].numpy()).sum()))
        out["depth"].append(np.interp([0.1 * L, 0.5 * L, 0.9 * L], centre, depth))
    return {k: np.array(v) for k, v in out.items()}


def main():
    torch.set_default_dtype(torch.float64)
    recharge = forcing()
    rows = []
    saved = {}
    for slope in SLOPES:
        # état de départ commun : nappe à mi-épaisseur partout
        h0 = lambda x: np.full_like(np.asarray(x, dtype=float), 0.5 * (D - ZR))
        t = time.time()
        ref = reference(slope, recharge, h0)
        print(f"pente {slope} : bilan de la référence, débit + débordement {ref['q'].sum() + ref['spill'].sum():.1f} mm", flush=True)
        ref2 = reference(slope, recharge, h0, cells=120, dt=0.01)
        e_ref = np.abs(ref2["q"] - ref["q"]).mean() / ref["q"].mean()
        print(f"pente {slope} : pointe d'orage de la référence à 120 mailles sur 240 : {ref2['q'][180:215].max() / ref['q'][180:215].max():.3f}", flush=True)
        print(f"pente {slope} : référence {time.time() - t:.0f} s, écart 120 contre 240 mailles {e_ref:.4f} du débit moyen ; débit moyen {ref['q'].mean():.3f} mm/j, débordement {ref['spill'].sum():.1f} mm, part pleine moyenne {ref['full'].mean():.3f}", flush=True)
        saved[f"ref_{slope}"] = np.stack([ref["q"], ref["spill"], ref["full"]])
        for n_pos in POSITIONS:
            for sub in SUBSTEPS:
                c = column(slope, recharge, h0, n_pos, sub, sys.argv[1], RATIO)
                eq = np.abs(c["q"] - ref["q"]).mean() / ref["q"].mean()
                es = (c["spill"].sum() - ref["spill"].sum())
                ef = c["full"].mean() - ref["full"].mean()
                ed = np.abs(c["depth"] - ref["depth"]).mean(0)
                peak = c["q"][180:215].max() / ref["q"][180:215].max()
                rec = c["q"][150] / ref["q"][150]
                rows.append((slope, n_pos, sub, eq, es, ef, *ed, peak, rec))
                saved[f"col_{slope}_{n_pos}_{sub}"] = np.stack([c["q"], c["spill"], c["full"]])
                print(f"  N {n_pos:d} sous-pas {sub:d} : écart du débit {eq:.3f}, débordement {es:+.1f} mm, part pleine {ef:+.3f}, profondeur à 10/50/90 % {np.round(ed, 2).tolist()} m, pointe d'orage {peak:.2f}, débit au jour 150 {rec:.2f}", flush=True)
    if len(sys.argv) > 2:
        np.savez_compressed(sys.argv[2], rows=np.array(rows), **saved)


if __name__ == "__main__":
    main()
