"""Cible du partage de la pluie d'été, mesurée sur les observations seules : quelle part de la pluie d'un épisode rejoint la rivière dans la semaine, et de quoi elle dépend.

Épisode (définition du 30 octobre, celle des coefficients déjà cités) : de juin à octobre, apport au sol d'au moins 10 mm après trois jours totalisant au plus 2 mm ; coefficient = somme sur 7 jours des hausses du débit au-dessus du débit de la veille, divisée par la pluie des 7 jours. Variables de l'épisode : pluie des 7 jours (mm), débit de la veille (mm/j), déficit des 30 jours précédents (ETP moins apport, mm), intensité horaire maximale du jour de l'épisode et du lendemain (mm/h, moyenne de bassin).
Trois lectures : (1) élasticités du coefficient à l'intérieur d'une station (effets fixes de station, moindres carrés sur les logarithmes, déficit et mois en niveau) ; (2) coefficient médian par classes croisées ; (3) d'une station à l'autre, le coefficient ramené à un épisode de référence est-il prédit par les attributs du bassin (chaque territoire prédit par les autres, gain d'erreur absolue contre la moyenne des autres).
Usage : rain_partition_target.py <bassins.npz> <intensite-horaire.npz> <sortie.csv> [hand-bassins.npz]
"""
import sys

import numpy as np
import pandas as pd

STORM_MM = 10.0
DRY_MM = 2.0
WINDOW = 7
DEFICIT_DAYS = 30


def episodes(z, hourly):
    dates = pd.DatetimeIndex(z["dates"])
    month = dates.month.to_numpy()
    rows = []
    for j, sid in enumerate(z["station_ids"]):
        ap = z["apport"][:, j].astype(float)
        etp = z["etp"][:, j].astype(float)
        q = z["q_obs"][:, j].astype(float) * 86.4 / float(z["area_km2"][j])
        imax = hourly["max_hourly_mm"][:, j].astype(float)
        deficit = pd.Series(etp - ap).rolling(DEFICIT_DAYS).sum().shift(1).to_numpy()
        for t in range(DEFICIT_DAYS + 1, len(dates) - WINDOW):
            if month[t] < 6 or month[t] > 10 or not ap[t] >= STORM_MM or ap[t - 3:t].sum() > DRY_MM or np.isnan(q[t - 1:t + WINDOW]).any() or q[t - 1] <= 0:
                continue
            rain = ap[t:t + WINDOW].sum()
            rise = np.clip(q[t:t + WINDOW] - q[t - 1], 0.0, None).sum()
            rows.append((str(sid), dates[t], month[t], rain, ap[t], q[t - 1], deficit[t], np.nanmax(imax[t:t + 2]), rise / rain, float(z["area_km2"][j])))
    return pd.DataFrame(rows, columns=["station", "date", "mois", "pluie_7j", "pluie_jour", "debit_veille", "deficit_30j", "intensite_max", "coefficient", "aire_km2"])


def within(df, cols):
    d = df[(df.coefficient > 0) & np.isfinite(df[cols]).all(axis=1)].copy()
    y = np.log(d.coefficient)
    x = d[cols].copy()
    x = x - x.groupby(d.station).transform("mean")
    y = y - y.groupby(d.station).transform("mean")
    xs = x / x.std()
    beta, *_ = np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=None)
    bstd, *_ = np.linalg.lstsq(xs.to_numpy(), y.to_numpy(), rcond=None)
    resid = y.to_numpy() - x.to_numpy() @ beta
    dof = len(d) - d.station.nunique() - len(cols)
    cov = np.linalg.inv(x.to_numpy().T @ x.to_numpy()) * (resid @ resid) / dof
    r2 = 1.0 - (resid @ resid) / (y.to_numpy() @ y.to_numpy())
    return beta, np.sqrt(np.diag(cov)), bstd, r2, len(d), d.station.nunique()


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    hourly = np.load(sys.argv[2], allow_pickle=True)
    assert [str(s) for s in z["station_ids"]] == [str(s) for s in hourly["station_ids"]]
    df = episodes(z, hourly)
    df["territoire"] = df.station.str.split(":").str[0]
    df["log_pluie"] = np.log(df.pluie_7j)
    df["log_debit_veille"] = np.log(df.debit_veille)
    df["log_intensite"] = np.log(np.clip(df.intensite_max, 0.1, None))
    df["deficit_100mm"] = df.deficit_30j / 100.0
    df.to_csv(sys.argv[3], index=False)
    print(f"{len(df)} épisodes, {df.station.nunique()} stations ; coefficient nul dans {np.mean(df.coefficient <= 0):.1%} des épisodes ; coefficient médian {df.coefficient.median():.3f}")
    print(f"corrélations de rang entre variables d'épisode (dans la station) : pluie-intensité {df.groupby('station')[['log_pluie', 'log_intensite']].corr(method='spearman').xs('log_pluie', level=1).log_intensite.median():.2f} ; débit de la veille-déficit {df.groupby('station')[['log_debit_veille', 'deficit_100mm']].corr(method='spearman').xs('log_debit_veille', level=1).deficit_100mm.median():.2f}")
    sets = {"pluie, débit de la veille": ["log_pluie", "log_debit_veille"], "pluie, déficit": ["log_pluie", "deficit_100mm"], "pluie, débit de la veille, déficit": ["log_pluie", "log_debit_veille", "deficit_100mm"], "pluie, débit de la veille, déficit, intensité": ["log_pluie", "log_debit_veille", "deficit_100mm", "log_intensite"]}
    groups = {"province": df, "moins de 100 km²": df[df.aire_km2 < 100], "100 à 1 000 km²": df[(df.aire_km2 >= 100) & (df.aire_km2 < 1000)], "plus de 1 000 km²": df[df.aire_km2 >= 1000]}
    groups.update({t: g for t, g in df.groupby("territoire") if g.station.nunique() >= 10})
    for gname, g in groups.items():
        print(f"== {gname}")
        for name, cols in sets.items():
            beta, se, bstd, r2, n, ns = within(g, cols)
            print(f"  {name} ({n} épisodes, {ns} stations, R² dans la station {r2:.2f}) : " + " ; ".join(f"{c} {b:+.2f} ± {s:.2f} (normé {bs:+.2f})" for c, b, s, bs in zip(cols, beta, se, bstd)))
    print("== coefficient médian par classe de pluie (lignes) et tiers du débit de la veille dans la station (colonnes), province")
    d = df.copy()
    d["classe_pluie"] = pd.cut(d.pluie_7j, [0, 20, 35, 55, 1e9], labels=["10-20", "20-35", "35-55", "55+"])
    d["tiers_debit"] = d.groupby("station").debit_veille.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=["bas", "moyen", "haut"]) if len(v) >= 6 else np.nan)
    d["tiers_intensite"] = d.groupby("station").intensite_max.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=["faible", "moyenne", "forte"]) if len(v) >= 6 else np.nan)
    d["tiers_deficit"] = d.groupby("station").deficit_30j.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=["humide", "moyen", "sec"]) if len(v) >= 6 else np.nan)
    for col in ("tiers_debit", "tiers_deficit", "tiers_intensite"):
        print(f"-- {col}")
        print(d.pivot_table(index="classe_pluie", columns=col, values="coefficient", aggfunc="median", observed=True).round(3).to_string())
        print(d.pivot_table(index="classe_pluie", columns=col, values="coefficient", aggfunc="size", observed=True).to_string())
    print("== écoulement d'épisode (mm) selon la pluie : médiane par classe, province")
    d["ecoulement_mm"] = d.coefficient * d.pluie_7j
    print(d.groupby("classe_pluie", observed=True).agg(episodes=("coefficient", "size"), pluie=("pluie_7j", "median"), ecoulement=("ecoulement_mm", "median"), coefficient=("coefficient", "median")).round(3).to_string())
    names = [str(n) for n in z["attribute_names"]]
    attrs = pd.DataFrame(z["attributes"], columns=names, index=[str(s) for s in z["station_ids"]])
    attrs["log_aire"] = np.log(z["area_km2"])
    if len(sys.argv) > 4:
        h = np.load(sys.argv[4], allow_pickle=True)
        print("attributs de hauteur :", h.files)
    ref = df[df.coefficient > 0].copy()
    beta, *_ = within(ref, ["log_pluie", "log_debit_veille"])
    ref["log_c_ref"] = np.log(ref.coefficient) - beta[0] * (ref.log_pluie - np.log(25.0))
    st = ref.groupby("station").agg(log_c=("log_c_ref", "median"), n=("log_c_ref", "size"), territoire=("territoire", "first"))
    st = st[st.n >= 15].join(attrs)
    print(f"== d'une station à l'autre : coefficient ramené à 25 mm de pluie, {len(st)} stations d'au moins 15 épisodes ; médiane {np.exp(st.log_c.median()):.3f}, 10e et 90e centiles {np.exp(st.log_c.quantile(0.1)):.3f} et {np.exp(st.log_c.quantile(0.9)):.3f}")
    families = {"relief (pente, longueur de versant, indice topographique)": ["slope", "hillslope_length_m", "twi_moyenne", "twi_part_sup_10"], "texture SIIGSOL": ["f_sand", "f_clay"], "couvert (forêt, agriculture, urbain, imperméable)": ["f_forest", "f_agriculture", "f_urban", "impervious"], "eau (lacs, milieux humides, eau libre)": ["lake_fraction", "f_wetland", "f_water"], "roc (profondeur)": ["depth_to_bedrock_m"], "aire": ["log_aire"]}
    families["tout"] = [c for cols in families.values() for c in cols]
    terr = [t for t, g in st.groupby("territoire") if len(g) >= 5]
    for name, cols in families.items():
        err, base = [], []
        for t in terr:
            train, test = st[(st.territoire != t) & st.territoire.isin(terr)], st[st.territoire == t]
            mu, sd = train[cols].mean(), train[cols].std().replace(0.0, 1.0)
            a = np.c_[np.ones(len(train)), ((train[cols] - mu) / sd).to_numpy()]
            coef = np.linalg.solve(a.T @ a + 1.0 * np.eye(a.shape[1]), a.T @ train.log_c.to_numpy())
            pred = np.c_[np.ones(len(test)), ((test[cols] - mu) / sd).to_numpy()] @ coef
            err.append(np.abs(pred - test.log_c.to_numpy()))
            base.append(np.abs(train.log_c.mean() - test.log_c.to_numpy()))
        err, base = np.concatenate(err), np.concatenate(base)
        print(f"  {name} : gain {1.0 - err.mean() / base.mean():+.0%} (erreur absolue moyenne du logarithme {err.mean():.2f} contre {base.mean():.2f}, {len(err)} stations, {len(terr)} territoires)")


if __name__ == "__main__":
    main()
