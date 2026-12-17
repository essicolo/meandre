"""Perte de validation (somme des termes, moyenne sur les stations finies) aux itérations 10 et 20, stations écartées du pli puis gardées."""
import sys
import numpy as np
import pandas as pd
for arm in sys.argv[1:]:
    for it in (10, 20):
        rows = []
        for k in (0, 1, 2):
            try:
                v = pd.read_csv(f"/root/out/{arm}_{k}/validation-it{it:04d}.csv", index_col=0)
            except FileNotFoundError:
                continue
            rows.append(v)
        if not rows:
            continue
        v = pd.concat(rows)
        terms = [c for c in v.columns if c != "ecartee"]
        out = []
        for flag in (True, False):
            w = v[v.ecartee == flag][terms].replace([np.inf, -np.inf], np.nan)
            out.append(round(float(w.mean().sum()), 3))
        print(arm, it, "ecartees", out[0], "gardees", out[1])
