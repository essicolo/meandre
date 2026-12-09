"""Convertit le jeu des bassins jaugés (`lstm-benchmark/build_dataset.py`) au format générique de neuralhydrology.

Écrit `time_series/<bassin>.nc` (forçage journalier, température moyenne `tmean_c`, ETP de Hargreaves-Samani `pet_mm` en mm/j tirée de Tmin, Tmax et du rayonnement extraterrestre à la latitude du bassin, pour le modèle hybride à stocks, et débit spécifique `qobs_mm`, en mm/j, débit de la station rapporté à son aire de drainage), `attributes/attributes.csv` (attributs statiques, index `gauge_id`) et les listes de bassins : `train.txt` (stations hors du pli écarté), `all.txt` (toutes), `held.txt` (stations du pli écarté). Le nom d'un bassin est l'identifiant de la station, deux-points remplacé par un tiret bas.

    python to_neuralhydrology.py dataset.npz plis/pli1.txt sortie/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Copies non normalisées lues par le modèle conceptuel de l'hybride ; neuralhydrology duplique une colonne présente à la fois dans les entrées du LSTM et dans celles du modèle conceptuel.
CONCEPTUAL = ("precipitation_mm", "pet_mm", "tmin_c", "tmax_c")


def main(dataset, held_file, out):
    out = Path(out)
    (out / "time_series").mkdir(parents=True, exist_ok=True)
    (out / "attributes").mkdir(parents=True, exist_ok=True)
    z = np.load(dataset, allow_pickle=True)
    dates = pd.DatetimeIndex(np.array(z["dates"]).astype("datetime64[D]"))
    ids = [str(s) for s in z["station_ids"]]
    names = [str(n) for n in z["forcing_names"]]
    static_names = [str(n) for n in z["static_names"]]
    static = z["static"].astype(np.float64)
    area = np.exp(static[:, static_names.index("log_area_km2")])
    q_mm = z["observed"].astype(np.float64) * 86.4 / area[None, :]
    basin = [s.replace(":", "_") for s in ids]
    tmin = z["forcing"][:, :, names.index("tmin_c")].astype(np.float64)
    tmax = z["forcing"][:, :, names.index("tmax_c")].astype(np.float64)
    tmean = 0.5 * (tmin + tmax)
    phi = np.deg2rad(static[:, static_names.index("lat")])[None, :]
    doy = dates.dayofyear.to_numpy()[:, None]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    ra = 24.0 * 60.0 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws))  # MJ/m²/j, FAO-56 équation 21
    pet = np.clip(0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(np.clip(tmax - tmin, 0.0, None)), 0.0, None)  # Hargreaves-Samani, mm/j
    for k, b in enumerate(basin):
        data = {n: ("date", z["forcing"][:, k, i].astype(np.float32)) for i, n in enumerate(names)}
        data["tmean_c"] = ("date", tmean[:, k].astype(np.float32))
        data["pet_mm"] = ("date", pet[:, k].astype(np.float32))
        data["qobs_mm"] = ("date", q_mm[:, k].astype(np.float32))
        for name in CONCEPTUAL:
            data[f"{name}_raw"] = data[name]
        xr.Dataset(data, coords={"date": dates}).to_netcdf(out / "time_series" / f"{b}.nc")
    pd.DataFrame(static, index=pd.Index(basin, name="gauge_id"), columns=static_names).to_csv(out / "attributes" / "attributes.csv")
    held = {line.strip() for line in Path(held_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    (out / "all.txt").write_text("\n".join(basin) + "\n", encoding="utf-8")
    (out / "train.txt").write_text("\n".join(b for s, b in zip(ids, basin) if s not in held) + "\n", encoding="utf-8")
    (out / "held.txt").write_text("\n".join(b for s, b in zip(ids, basin) if s in held) + "\n", encoding="utf-8")
    print(f"{len(basin)} bassins, {len(held)} écartés, {dates[0].date()} à {dates[-1].date()}, forçage {names}, {len(static_names)} attributs")


if __name__ == "__main__":
    main(*sys.argv[1:4])
