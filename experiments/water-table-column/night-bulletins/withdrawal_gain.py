# Écart de perte par station, stations jamais vues (plis 0-2, ecartee vrai), entre deux calages, selon l'intensité du pompage souterrain rapporté au débit d'été observé.
import sys, numpy as np, pandas as pd
a, b = sys.argv[1], sys.argv[2]
def held(arm):
    t = pd.concat([pd.read_csv(f"/root/out/{arm}_{f}/validation-it00{'00' if arm.startswith('sonde') else '20'}.csv", index_col=0) for f in (0, 1, 2)])
    t = t[t.ecartee]
    t["perte"] = t[["synchronisme", "volume", "variabilite", "pointes", "etiage_ete", "soutien", "variations"]].sum(1)
    return t
A, B = held(a), held(b)
W = np.load("/root/data/prelevements-bassins.npz", allow_pickle=True)
D = np.load("/root/data/bassins-quebec-v2-siigsol.npz", allow_pickle=True)
ids = list(D["station_ids"]); dates = D["dates"].astype("datetime64[D]"); m = (dates.astype("datetime64[M]").astype(int) % 12) + 1
summer = np.isin(m, [7, 8, 9])
q = D["q_obs"].astype(float); area = D["area_km2"]
qmm = q * 86400.0 / (area * 1e6) * 1000.0
wid = list(W["station_ids"])
rows = []
for s in A.index.intersection(B.index):
    k = ids.index(s); j = wid.index(s)
    share = np.nanmean(W["gw_pumping_mm"][summer, j]) / np.nanmean(qmm[summer, k])
    rows.append((s, share, A.loc[s, "perte"], B.loc[s, "perte"], A.loc[s, "etiage_ete"], B.loc[s, "etiage_ete"]))
r = pd.DataFrame(rows, columns=["station", "pompage_sur_debit_ete", "perte_" + a, "perte_" + b, "etiage_" + a, "etiage_" + b])
r["gain"] = r["perte_" + a] - r["perte_" + b]
r["classe"] = pd.cut(r.pompage_sur_debit_ete, [-1, 0.005, 0.02, 0.05, 10], labels=["<0,5 %", "0,5-2 %", "2-5 %", ">5 %"])
print(r.groupby("classe", observed=True).agg(n=("gain", "size"), gain_median=("gain", "median"), gain_moyen=("gain", "mean")).round(3).to_string())
print(r.sort_values("pompage_sur_debit_ete", ascending=False).head(10).round(3).to_string(index=False))
