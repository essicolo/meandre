"""Compare les mêmes épisodes de décrue dans les exports régionaux du pilote.

Usage : python paired-recessions.py dossier territoire préfixe
Entrées : <préfixe>-<territoire>-{baseline,hillslope,coupling}-{q,flux}.npz.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_pair(folder, stem):
    with np.load(folder / f"{stem}-q.npz", allow_pickle=True) as q:
        dates = pd.DatetimeIndex(q["dates"])
        stations = q["station_ids"].astype(str)
        series = {k: q[k] for k in ("q_sim", "q_obs")}
    with np.load(folder / f"{stem}-flux.npz", allow_pickle=True) as flux:
        np.testing.assert_array_equal(stations, flux["station_ids"].astype(str))
        np.testing.assert_array_equal(dates, pd.to_datetime(flux["dates"]))
        series.update({k: flux["basin_" + k] for k in
                       ("precipitation", "swe", "prod_hypo", "recharge", "q_baseflow")})
    if not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("Calendrier journalier discontinu")
    return dates, stations, series


def peak_and_low(observed, sim):
    peak = observed.idxmax()
    window = sim.loc[max(0, peak-3):min(len(sim)-1, peak+3)]
    q7 = observed.rolling(7).mean()
    sim7 = sim.rolling(7).mean()
    block = slice(max(0, peak-3), peak+4)
    return dict(q7_obs=q7.min(), q7_sim=sim7.min(), pointe_obs=observed.max(),
                pointe_sim=window.max(), delai_j=window.idxmax()-peak,
                volume7_obs_m3=86400*observed.iloc[block].sum(min_count=7),
                volume7_sim_m3=86400*sim.iloc[block].sum(min_count=7))


def compare(folder, region, prefix, variants=("baseline", "hillslope", "coupling")):
    stem = f"{prefix}-{region}"
    runs = {}
    for name in variants:
        dates, ids, series = load_pair(folder, f"{stem}-{name}")
        if runs:
            np.testing.assert_array_equal(calendar, dates)
            np.testing.assert_array_equal(stations, ids)
            for key in ("q_obs", "precipitation"):
                np.testing.assert_allclose(runs["baseline"][key], series[key], equal_nan=True)
        calendar, stations = dates, ids
        runs[name] = series
    events, seasonal, annual = [], [], []
    for j, station in enumerate(stations):
        obs = runs["baseline"]["q_obs"][:, j]
        valid = np.isfinite(obs) & (obs > 0)
        dry = (runs["baseline"]["precipitation"][:, j] <= 0.5)
        for series in runs.values():
            dry &= series["swe"][:, j] < 0.1
        falling = np.r_[False, valid[:-1] & (np.diff(obs) < 0)]
        # La sélection sur une baisse observée favorise les pentes observées
        # fortes. Le second échantillon est défini uniquement par le temps sec
        # et la disponibilité des observations, débit montant compris.
        weather = valid & np.r_[False, valid[:-1]] & dry & np.r_[False, dry[:-1]] & dates.month.isin(range(6, 11))
        segments = []
        for selection, mask in (("baisse_observee", weather & falling), ("temps_sec", weather)):
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
            segments.extend((selection, start, end) for start, end in edges)
        for selection, start, end in segments:
            if end - start < 4:
                continue
            for name, series in runs.items():
                for phase, first in (("debut", start), ("fin", end - 2)):
                    stop = first + 1
                    sim = series["q_sim"][:, j]
                    if min(sim[first - 1], sim[stop]) <= 0:
                        continue
                    events.append(dict(station=station, date=dates[start], selection=selection, phase=phase, variante=name,
                                       jours=end-start, baisse_obs=100*(1-(obs[stop]/obs[first-1])**0.5),
                                       baisse_sim=100*(1-(sim[stop]/sim[first-1])**0.5),
                                       **{k: series[k][first:stop+1, j].mean() for k in
                                          ("prod_hypo", "recharge", "q_baseflow")}))
        for year in dates.year.unique():
            full_year = dates.year == year
            for period, rows in ((full_year, annual), (full_year & dates.month.isin(range(6, 10)), seasonal)):
                known = np.isfinite(obs[period]) & (obs[period] >= 0)
                if known.mean() < 0.95:
                    continue
                observed = pd.Series(np.where(known, obs[period], np.nan))
                for name, series in runs.items():
                    sim = pd.Series(np.where(known, series["q_sim"][period, j], np.nan))
                    rows.append(dict(station=station, annee=year, variante=name,
                                     **peak_and_low(observed, sim)))
    for suffix, rows in (("episodes", events), ("etes", seasonal), ("annees", annual)):
        pd.DataFrame(rows).to_csv(folder / f"{stem}-{suffix}.csv", index=False)
    summers = pd.DataFrame(seasonal)
    summers["periode"] = np.where(summers.annee < 2022, "2019-2021", "2022-2024")
    # Écart absolu en m³/s à chaque station. La médiane porte sur les étés
    # d'une station, sans donner davantage de poids aux grosses rivières.
    for metric in ("q7", "pointe"):
        summers[metric] = (summers[f"{metric}_sim"] - summers[f"{metric}_obs"]).abs()
    errors = summers.groupby(["station", "periode", "variante"])[["q7", "pointe"]].median()
    changes = errors.sub(errors.xs("baseline", level="variante").reindex(
        errors.index.droplevel("variante")).to_numpy())
    changes.to_csv(folder / f"{stem}-ecarts-par-station.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("region")
    parser.add_argument("prefix")
    args = parser.parse_args()
    compare(args.folder, args.region, args.prefix)
