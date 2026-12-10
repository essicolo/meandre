"""Réponse du modèle aux prélèvements : écart de débit entre la passe provinciale avec prélèvements et celle sans, rapporté aux prélèvements nets en amont.

Pour chaque station et chaque saison, débit sans prélèvements moins débit avec, en m³/s, divisé par la somme des prélèvements nets en amont (eau de surface et nappe, en m³/s, rejets déduits). Un rapport voisin de 1 dit que l'eau prélevée manque à la rivière ; sous 1, une part est prise au stock (nappe vidée, lac abaissé) ou à l'évapotranspiration ; au-dessus de 1, le modèle amplifie le prélèvement, ce qu'aucune physique conservative ne permet en régime établi.

    python experiments/graph-gru/pumping_response.py D:/meandre-data/graph-gru/quebec D:/meandre-data/graph-gru/province/tout D:/meandre-data/graph-gru/province/tout-sans
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_graph import upstream_sets  # noqa: E402


def main():
    root, with_dir, without_dir = (Path(a) for a in sys.argv[1:4])
    g = np.load(root / "graph.npz")
    st = np.load(root / "stations.npz")
    w = np.load(root / "withdrawals.npz")
    dates = np.load(with_dir / "dates.npy")
    all_dates = np.load(root / "dates.npy")
    i0 = int(np.searchsorted(all_dates, dates[0]))
    q_with = np.load(with_dir / "q.npy", mmap_mode="r")
    q_without = np.load(without_dir / "q.npy", mmap_mode="r")
    n_all = g["topo_order"].shape[0]
    sets = upstream_sets(g["edge_index"], st["station_idx"], n_all)
    taken = np.zeros((dates.size, n_all), np.float64)  # prélèvements nets en m³/s, positifs quand l'eau est retirée
    np.add.at(taken, (slice(None), w["surface_nodes"]), -np.asarray(w["surface_m3s"][i0:i0 + dates.size], np.float64))  # surface : la série est positive quand le tronçon reçoit ; add.at cumule les points d'un même tronçon
    ground = np.zeros_like(taken)
    np.add.at(ground, (slice(None), w["gw_nodes"]), -np.asarray(w["gw_m3s"][i0:i0 + dates.size], np.float64))
    taken += np.clip(ground, 0.0, None)  # nappe : le modèle ne prend que le prélèvement net positif de chaque tronçon et ignore les apports à la nappe
    gross = np.zeros_like(taken)  # retraits bruts, rejets non déduits : surface retirée plus pompage en nappe
    np.add.at(gross, (slice(None), w["surface_nodes"]), np.clip(-np.asarray(w["surface_m3s"][i0:i0 + dates.size], np.float64), 0.0, None))
    gross += np.clip(ground, 0.0, None)
    month = dates.astype("datetime64[M]").astype(int) % 12 + 1
    seasons = {"hiver": [12, 1, 2], "printemps": [3, 4, 5], "ete": [6, 7, 8], "automne": [9, 10, 11], "annee": list(range(1, 13))}  # la conservation se juge sur l'année : une saison peut puiser au stock
    rows = []
    for k, sid in enumerate(st["station_ids"]):
        node = int(st["station_idx"][k])
        up = sets[k]
        dq = np.asarray(q_without[:, node], np.float64) - np.asarray(q_with[:, node], np.float64)
        withdrawn = taken[:, up].sum(1)
        row_gross = gross[:, up].sum(1)
        row = {"station": str(sid), "aire_km2": float(g["area_km2_physical"][node]), "debit_moyen_m3s": float(np.mean(q_without[:, node]))}
        for name, months in seasons.items():
            m = np.isin(month, months)
            row[f"prelevement_{name}_m3s"] = float(withdrawn[m].mean())
            row[f"ecart_{name}_m3s"] = float(dq[m].mean())
            row[f"rapport_{name}"] = float(dq[m].mean() / withdrawn[m].mean()) if abs(withdrawn[m].mean()) > 1e-3 else float("nan")
        row["prelevement_brut_annee_m3s"] = float(row_gross.mean())
        row["ecart_moins_net_sur_brut"] = float((dq.mean() - withdrawn.mean()) / row_gross.mean()) if row_gross.mean() > 1e-3 else float("nan")  # écart à la conservation rapporté aux retraits bruts : ne s'emballe pas quand rejets et retraits se compensent
        rows.append(row)
    tab = pl.DataFrame(rows)
    tab.write_csv(with_dir / "reponse-prelevements.csv")
    sel = tab.filter(pl.col("prelevement_ete_m3s").abs() > 1e-3)
    print(f"{sel.height} stations avec un prélèvement net d'été d'au moins 1 L/s en amont, sur {tab.height}")
    with pl.Config(tbl_rows=10, float_precision=3):
        print(sel.select(pl.col("^rapport_.*$").median().name.suffix("_mediane")))
        print(sel.select(pl.col("^rapport_.*$").quantile(0.1).name.suffix("_q10")))
        print(sel.select(pl.col("^rapport_.*$").quantile(0.9).name.suffix("_q90")))
    big = tab.filter(pl.col("prelevement_brut_annee_m3s") > 1e-3)
    print(f"Conservation sur l'année, {big.height} stations à au moins 1 L/s de retraits bruts en amont : (baisse du débit moins prélèvement net) / retraits bruts, médiane {big['ecart_moins_net_sur_brut'].median():.3f}, 10e centile {big['ecart_moins_net_sur_brut'].quantile(0.1):.3f}, 90e {big['ecart_moins_net_sur_brut'].quantile(0.9):.3f} ; somme des stations : baisse du débit {big['ecart_annee_m3s'].sum():.3f} m³/s pour un net de {big['prelevement_annee_m3s'].sum():.3f} et un brut de {big['prelevement_brut_annee_m3s'].sum():.3f}")


if __name__ == "__main__":
    main()
