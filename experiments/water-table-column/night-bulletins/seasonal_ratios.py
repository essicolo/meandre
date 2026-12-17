"""Rapports simulé sur observé par saison, crue annuelle et étiages sur 7 jours, stations jamais vues (chaque station prise dans le pli qui l'écartait), jours mesurés de 2019 à 2021, médiane des stations."""
import sys
import numpy as np
import pandas as pd
out = "/root/out"
rows = {}
for arm in sys.argv[1:]:
    sims = []
    for k in (0, 1, 2):
        z = np.load(f"{out}/{arm}_{k}/series-it0020.npz", allow_pickle=True)
        v = pd.read_csv(f"{out}/{arm}_{k}/validation-it0020.csv", index_col=0)
        ids = [str(s) for s in z["station_ids"]]
        held = set(v.index[v.ecartee.astype(bool)])
        df = pd.DataFrame(z["q_sim"], index=pd.DatetimeIndex(z["dates"]), columns=ids)
        sims.append(df[[s for s in ids if s in held]])
        qo = pd.DataFrame(z["q_obs"], index=pd.DatetimeIndex(z["dates"]), columns=ids)
    sim = pd.concat(sims, axis=1)
    obs = qo[sim.columns]
    per = (sim.index >= "2019-01-01") & (sim.index <= "2021-12-31")
    sim, obs = sim[per], obs[per]
    m = obs.notna() & sim.notna()
    s, o = sim.where(m), obs.where(m)
    res = {}
    seasons = {"printemps": [3, 4, 5], "ete": [6, 7, 8, 9], "automne": [10, 11], "hiver": [12, 1, 2]}
    for name, months in seasons.items():
        sel = s.index.month.isin(months)
        r = s[sel].sum() / o[sel].sum()
        r = r[(m[sel].sum() > 30 * len(months))]
        res[name] = (round(float(r.median()), 2), int(r.notna().sum()))
    def annual(df, months, how):
        out_ = []
        for y in (2019, 2020, 2021):
            sel = (df.index.year == y) & df.index.month.isin(months)
            d = df[sel]
            if how == "max":
                out_.append(d.max().where(d.notna().sum() > 0.9 * len(d)))
            else:
                out_.append(d.rolling(7).mean().min().where(d.notna().sum() > 0.9 * len(d)))
        return pd.concat(out_, axis=1).mean(axis=1)
    for name, months, how in (("crue", list(range(1, 13)), "max"), ("etiage_ete", [6, 7, 8, 9], "min"), ("etiage_hiver", [1, 2, 3], "min")):
        r = annual(s, months, how) / annual(o, months, how)
        r = r.replace([np.inf, -np.inf], np.nan)
        res[name] = (round(float(r.median()), 2), int(r.notna().sum()))
    rows[arm] = res
print(pd.DataFrame(rows).to_string())
