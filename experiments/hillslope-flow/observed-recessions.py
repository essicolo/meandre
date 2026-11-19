"""Décrues observées par station, confrontées au temps de vidange de la loi de versant saturé.

Pour chaque station : séquences de juin à octobre où le débit observé décroît strictement pendant au
moins cinq jours (quatre intervalles), taux de décroissance k = −ln(Q(t+1)/Q(t)) sur les deux
premiers et les deux derniers intervalles, médianes par station. Temps de décrue observé
τ_obs = 1 / k. Pour le bassin amont de la station : médianes, sur ses tronçons de rivière, du temps
de vidange de la loi de versant saturé à facteur unité,
τ₁ = (porosité − capacité au champ) · L / (K_sat_3 · sin(pente)),
L tirée du GRHQ. Si la loi est juste avec un seul facteur, f = τ₁ / τ_obs est le même partout.

Usage : python observed-recessions.py <dossier des bases DuckDB> <longueur-versant-grhq.parquet> <cache par tronçon du modèle figé> <sortie.csv>
"""
import glob
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")

import duckdb
import numpy as np
import polars as pl

base_dir, lengths_path, cache_path, out_path = sys.argv[1:5]
MONTHS = (6, 7, 8, 9, 10)
MIN_INTERVALS = 4

lengths = pl.read_parquet(lengths_path)
cache = np.load(cache_path)
key = lambda lon, lat: np.round(lon, 4) * 1e6 + np.round(lat, 4)
field_at = {k: i for i, k in enumerate(key(cache["coords"][:, 0], cache["coords"][:, 1]))}
length_at = dict(zip(key(lengths["lon"].to_numpy(), lengths["lat"].to_numpy()), lengths["longueur_versant_grhq_m"].to_numpy()))

rows = []
for base in sorted(glob.glob(base_dir + "/*.duckdb")):
    territory = os.path.basename(base)[:-7]
    if territory == "quebec":
        continue
    con = duckdb.connect(base, read_only=True)
    if "observations" not in [r[0] for r in con.sql("show tables").fetchall()]:
        continue
    nodes = con.sql("select n.node_idx, n.lon, n.lat, n.is_lake, t.slope_fraction from nodes n join territorial t using(node_idx)").pl()
    edges = con.sql("select src, dst from edges").pl()
    upstream = {}
    for s, d in zip(edges["src"].to_list(), edges["dst"].to_list()):
        upstream.setdefault(d, []).append(s)
    node_row = {n: i for i, n in enumerate(nodes["node_idx"].to_list())}
    lon, lat = nodes["lon"].to_numpy(), nodes["lat"].to_numpy()
    k_nodes = key(lon, lat)
    tau1 = np.full(len(nodes), np.nan)
    # Géométrie seule, sans paramètre appris : L / sin(pente), en mètres.
    geometry = np.full(len(nodes), np.nan)
    length_grhq = np.full(len(nodes), np.nan)
    for i, k in enumerate(k_nodes):
        j = field_at.get(k)
        L = length_at.get(k)
        if j is None or L is None or not np.isfinite(L) or nodes["is_lake"][i]:
            continue
        sinb = np.sin(np.arctan(nodes["slope_fraction"][i]))
        drain = cache["param_porosity_3"][j] - cache["param_theta_fc_3"][j]
        if sinb > 0:
            tau1[i] = drain * L / (cache["param_K_sat_3"][j] * sinb)
            geometry[i] = L / sinb
        length_grhq[i] = L if L is not None else np.nan
    stations = con.sql("select station_id, node_idx, drainage_area_km2 from stations where node_idx is not null").pl()
    for sid, node, area in stations.iter_rows():
        # Bassin amont : le tronçon de la station et tout ce qui s'y déverse.
        basin, stack = set(), [node]
        while stack:
            n = stack.pop()
            if n in basin:
                continue
            basin.add(n)
            stack.extend(upstream.get(n, []))
        idx = [node_row[n] for n in basin if n in node_row]
        t1 = tau1[idx]
        t1 = t1[np.isfinite(t1)]
        geo = geometry[idx]
        geo = geo[np.isfinite(geo)]
        lg = length_grhq[idx]
        lg = lg[np.isfinite(lg)]
        lake_share = float(np.mean(nodes["is_lake"].to_numpy()[idx])) if idx else np.nan
        q = con.sql("select date, discharge from observations where station_id = ? and not coalesce(reconstructed, false) and discharge > 0 order by date", params=[sid]).pl()
        if q.height < 365 or t1.size == 0:
            continue
        dates = q["date"].to_numpy().astype("datetime64[D]")
        flow = q["discharge"].to_numpy()
        month = q["date"].dt.month().to_numpy()
        consecutive = np.diff(dates).astype(int) == 1
        falling = (flow[1:] < flow[:-1]) & consecutive & np.isin(month[1:], MONTHS)
        early, late, count = [], [], 0
        start = None
        for t in range(len(falling) + 1):
            if t < len(falling) and falling[t]:
                start = t if start is None else start
                continue
            if start is not None and t - start >= MIN_INTERVALS:
                rate = -np.log(flow[start + 1:t + 1] / flow[start:t])
                early.append(np.mean(rate[:2])); late.append(np.mean(rate[-2:])); count += 1
            start = None
        if count < 3:
            continue
        rows.append(dict(territoire=territory, station=sid, aire_km2=area, sequences=count, part_lacs=lake_share,
                         k_debut=float(np.median(early)), k_fin=float(np.median(late)),
                         tau1_median_j=float(np.median(t1)), geometrie_m=float(np.median(geo)), longueur_grhq_m=float(np.median(lg)) if lg.size else np.nan, troncons=int(t1.size)))
    print(territory, sum(r["territoire"] == territory for r in rows), "stations", flush=True)

out = pl.DataFrame(rows).with_columns(
    tau_obs_debut_j=1 / pl.col("k_debut"), tau_obs_fin_j=1 / pl.col("k_fin"),
    facteur_debut=pl.col("tau1_median_j") * pl.col("k_debut"), facteur_fin=pl.col("tau1_median_j") * pl.col("k_fin"))
out.write_csv(out_path)
print(out.group_by("territoire").agg(pl.len().alias("stations"), pl.col("tau_obs_debut_j").median().round(1), pl.col("tau_obs_fin_j").median().round(1), pl.col("facteur_debut").median().round(0), pl.col("facteur_fin").median().round(0)).sort("facteur_fin"))
logs = out.select(pl.col("facteur_fin").log10(), pl.col("tau1_median_j").log10(), pl.col("tau_obs_fin_j").log10(), pl.col("part_lacs"), pl.col("aire_km2").log10()).drop_nulls()
print("corrélation log τ₁ / log τ_obs (fin) : %.2f" % np.corrcoef(logs["tau1_median_j"], logs["tau_obs_fin_j"])[0, 1])
print("dispersion de log10 f (fin) : écart-type %.2f décade ; de log10 τ₁ : %.2f" % (logs["facteur_fin"].std(), logs["tau1_median_j"].std()))
print("corrélation log f / part de lacs : %.2f ; log f / log aire : %.2f" % (np.corrcoef(logs["facteur_fin"], logs["part_lacs"])[0, 1], np.corrcoef(logs["facteur_fin"], logs["aire_km2"])[0, 1]))
