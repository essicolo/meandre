"""Décrues du modèle mesurées comme celles de l'observé, aux mêmes stations et les mêmes jours.

Lit un ou plusieurs fichiers `ETL_DUMP_Q` (q_sim, q_obs, station_ids, dates). Pour chaque station et
chaque série : séquences de juin à octobre où le débit OBSERVÉ décroît strictement pendant au moins
quatre intervalles ; sur ces mêmes jours, taux k = −ln(Q(t+1)/Q(t)) de l'observé et du simulé, sur les
deux derniers intervalles ; temps de décrue τ = 1 / médiane de k. Les séquences sont choisies sur
l'observé seul, pour que le simulé soit jugé sur les jours où la rivière se vide vraiment.

Usage : python simulated-recessions.py <fichier q npz> [autres...] ; avec --bases <dossier DuckDB>, ajoute l'aire et la part de lacs.
"""
import argparse
import glob
import os
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
MONTHS = (6, 7, 8, 9, 10)
MIN_INTERVALS = 4


def recession_time(obs, sim, months):
    falling = (obs[1:] < obs[:-1]) & np.isin(months[1:], MONTHS) & np.isfinite(obs[1:]) & np.isfinite(obs[:-1])
    k_obs, k_sim, start = [], [], None
    for t in range(len(falling) + 1):
        if t < len(falling) and falling[t]:
            start = t if start is None else start
            continue
        if start is not None and t - start >= MIN_INTERVALS:
            sl = slice(t - 2, t)
            k_obs.append(np.mean(-np.log(obs[sl.start + 1:sl.stop + 1] / obs[sl])))
            s0, s1 = sim[sl], sim[sl.start + 1:sl.stop + 1]
            if np.all(s0 > 0) and np.all(s1 > 0):
                k_sim.append(np.mean(-np.log(s1 / s0)))
        start = None
    if len(k_obs) < 2 or len(k_sim) < 2:
        return np.nan, np.nan, len(k_obs)
    # Un taux simule median nul ou negatif : le modele ne se vide pas quand la riviere se vide ; temps infini.
    ks = np.median(k_sim)
    return 1 / np.median(k_obs), (1 / ks if ks > 0 else np.inf), len(k_obs)


def basin_attributes(base_dir):
    import duckdb
    rows = {}
    for base in sorted(glob.glob(base_dir + "/*.duckdb")):
        if base.endswith("quebec.duckdb"):
            continue
        con = duckdb.connect(base, read_only=True)
        if "stations" not in [r[0] for r in con.sql("show tables").fetchall()]:
            continue
        lakes = dict(con.sql("select node_idx, is_lake from nodes").fetchall())
        upstream = {}
        for s, d in con.sql("select src, dst from edges").fetchall():
            upstream.setdefault(d, []).append(s)
        for sid, node, area in con.sql("select station_id, node_idx, drainage_area_km2 from stations where node_idx is not null").fetchall():
            basin, stack = set(), [node]
            while stack:
                n = stack.pop()
                if n not in basin:
                    basin.add(n); stack.extend(upstream.get(n, []))
            rows[os.path.basename(base)[:-7] + ":" + sid] = (os.path.basename(base)[:-7], area, float(np.mean([lakes.get(n, False) for n in basin])))
    return rows


parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--bases")
args = parser.parse_args()
attributes = basin_attributes(args.bases) if args.bases else {}
table = []
for path in args.files:
    d = np.load(path, allow_pickle=True)
    months = np.array([int(x[5:7]) for x in d["dates"]])
    for j, sid in enumerate(d["station_ids"]):
        tau_o, tau_s, n = recession_time(d["q_obs"][:, j], d["q_sim"][:, j], months)
        territory, area, lakes = attributes.get(str(sid), ("", np.nan, np.nan))
        table.append(dict(variante=os.path.basename(path)[:-4], station=str(sid), territoire=territory, aire_km2=area, part_lacs=lakes, sequences=n, tau_obs_j=tau_o, tau_sim_j=tau_s))
out = pl.DataFrame(table).drop_nulls().filter(pl.col("tau_obs_j").is_finite() & pl.col("tau_obs_j").gt(0) & pl.col("tau_sim_j").is_not_nan())
for variant, g in out.group_by("variante", maintain_order=True):
    print(f"{variant[0]} : stations ou le simule ne decroit pas pendant les decrues observees : {int((~g['tau_sim_j'].is_finite()).sum())} sur {g.height}")
out = out.filter(pl.col("tau_sim_j").is_finite())
out.write_csv(os.path.join(os.path.dirname(args.files[0]), "decrues-simulees.csv"))
for variant, g in out.group_by("variante", maintain_order=True):
    lo, ls = np.log10(g["tau_obs_j"].to_numpy()), np.log10(g["tau_sim_j"].to_numpy())
    line = f"{variant[0]} : {g.height} stations ; tau obs mediane {np.median(g['tau_obs_j']):.1f} j, sim {np.median(g['tau_sim_j']):.1f} j ; corr log {np.corrcoef(lo, ls)[0, 1]:.2f} ; erreur absolue log10 {np.mean(np.abs(ls - lo)):.3f}"
    if attributes:
        la = np.log10(g["aire_km2"].to_numpy()); lk = g["part_lacs"].to_numpy()
        ok = np.isfinite(la) & np.isfinite(lk)
        X = np.column_stack([np.ones_like(lo), la, lk])[ok]
        bo, *_ = np.linalg.lstsq(X, lo[ok], rcond=None); bs, *_ = np.linalg.lstsq(X, ls[ok], rcond=None)
        line += f" ; {int(ok.sum())} avec attributs"
        line += f" ; pente sur log aire obs {bo[1]:.2f} sim {bs[1]:.2f} ; sur part de lacs obs {bo[2]:.2f} sim {bs[2]:.2f}"
    print(line)
