"""Écart journalier apparié à la première jauge en aval du site X2047147."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def response(folder):
    rows = []
    for variant in ("baseline", "hillslope", "coupling"):
        with np.load(folder / f"recession-1119-mont-{variant}-q.npz", allow_pickle=True) as base, \
                np.load(folder / f"pulse-1119-mont-{variant}-q.npz", allow_pickle=True) as pulse:
            for key in ("dates", "station_ids"):
                np.testing.assert_array_equal(base[key], pulse[key])
            dates = pd.DatetimeIndex(base["dates"])
            ids = list(base["station_ids"].astype(str))
            delta = base["q_sim"].astype(float) - pulse["q_sim"]
            before = dates < "2022-08-01"
            np.testing.assert_allclose(delta[before], 0., atol=1e-6)
            for gauge in ("030353", "030345"):
                series = delta[~before, ids.index(gauge)]
                window = series[:365]
                day = int(np.argmax(window))
                rows.append(dict(variante=variant, station=gauge,
                                 pic_baisse_l_s=1000*window[day], jours_depuis_debut=day,
                                 volume_30j_m3=86400*sum(window[:30]),
                                 volume_365j_m3=86400*sum(window),
                                 prelevement_m3=86400*7*0.0155))
    table = pd.DataFrame(rows)
    table.to_csv(folder / "pulse-1119-reponse.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    response(Path(sys.argv[1]))
