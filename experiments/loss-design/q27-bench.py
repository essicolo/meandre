"""Ce que les termes d'étiage de la perte voient du Q2-7 d'été, sur les débits du modèle figé.

Chantier 10 quinquies : aucun terme ne vise le Q2-7. Avant d'en écrire un, deux questions se
répondent sans entraîner, sur les séries simulées et observées des stations :
  1. où tombent les jours que vise le terme des bas débits (sous le 30e centile observé de toute
     la série) : en été, ou en hiver sous glace ;
  2. l'erreur sur le Q2-7 se déduit-elle des termes en place (bas débits, soutien d'étiage, KGE),
     d'une station à l'autre.

Q2-7 d'été : la règle de la présentation, débit moyen sur 7 jours, minimum de juin à septembre de
chaque année, un été compte s'il a au moins 90 % de jours observés, médiane des minimums, au moins
deux étés.

    python experiments/loss-design/q27-bench.py <q-...npz>
"""
import sys

import numpy as np
import pandas as pd
import torch

from meandre.training.loss import differentiable_fdc_low_loss, differentiable_kge_loss, differentiable_low_flow_loss

PERIODS = {"2001-2021": ("2001-01-01", "2021-12-31"), "2022-2024": ("2022-01-01", "2024-12-31")}
SUMMER = (6, 7, 8, 9)


def q27(q_obs, q_sim, dates):
    """Q2-7 d'été observé et simulé, aux mêmes étés ; NaN s'il manque des étés."""
    frame = pd.DataFrame({"obs": q_obs, "sim": q_sim}, index=dates)
    minima = []
    for year, g in frame[frame.index.month.isin(SUMMER)].groupby(frame[frame.index.month.isin(SUMMER)].index.year):
        if g["obs"].notna().mean() < 0.9:
            continue
        roll = g.rolling(7).mean()
        minima.append((roll["obs"].min(), roll["sim"].min()))
    if len(minima) < 2:
        return np.nan, np.nan, len(minima), np.nan
    m = np.array(minima)
    # Variante candidate du terme : écart absolu des logarithmes du minimum de chaque été, moyenné.
    per_summer = float(np.mean(np.abs(np.log(np.maximum(m[:, 1], 1e-3) / np.maximum(m[:, 0], 1e-3)))))
    return float(np.median(m[:, 0])), float(np.median(m[:, 1])), len(minima), per_summer


def main(path):
    z = np.load(path, allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    rows = []
    for period, (start, end) in PERIODS.items():
        days = (dates >= start) & (dates <= end)
        d = dates[days]
        for j, station in enumerate(z["station_ids"]):
            o = z["q_obs"][days, j].astype(float)
            s = z["q_sim"][days, j].astype(float)
            ok = np.isfinite(o) & np.isfinite(s)
            if ok.sum() < 365:
                continue
            q27_obs, q27_sim, n_summers, per_summer = q27(o, s, d)
            if not np.isfinite(q27_obs) or q27_obs <= 0:
                continue
            to, ts = torch.tensor(o[ok]), torch.tensor(s[ok])
            low = o[ok] <= np.quantile(o[ok], 0.3)
            months = d[ok].month
            rows.append({
                "period": period, "station": str(station), "n_summers": n_summers, "summer_min_error": per_summer,
                "q27_obs": q27_obs, "q27_sim": q27_sim,
                "q27_log_ratio": np.log(max(q27_sim, 1e-3) / q27_obs),
                "low_flow": float(differentiable_low_flow_loss(to, ts)),
                "low_flow_signed": float(np.mean(np.log(s[ok][low].clip(0) + 1e-3) - np.log(o[ok][low] + 1e-3))),
                "fdc_low": float(differentiable_fdc_low_loss(to, ts)),
                "kge_loss": float(differentiable_kge_loss(to, ts)),
                "low_days_summer": float(np.isin(months[low], SUMMER).mean()),
                "low_days_winter": float(np.isin(months[low], (12, 1, 2, 3, 4)).mean()),
            })
    t = pd.DataFrame(rows)
    t["q27_error"] = t["q27_log_ratio"].abs()
    for period, g in t.groupby("period"):
        print(f"\n== {period} : {len(g)} stations avec un Q2-7 d'été")
        print(f"  écart |log Q2-7 simulé / observé| médian {g.q27_error.median():.3f} "
              f"(soit {100 * (np.exp(g.q27_error.median()) - 1):.0f} %), biais médian {g.q27_log_ratio.median():+.3f}")
        print(f"  jours visés par le terme des bas débits : {100 * g.low_days_summer.median():.0f} % en juin-septembre, "
              f"{100 * g.low_days_winter.median():.0f} % de décembre à avril (médianes par station)")
        print(f"  stations dont moins d'un quart des jours visés tombent en été : {int((g.low_days_summer < 0.25).sum())}")
        print("  corrélation de rang, entre stations, avec l'écart du Q2-7 :")
        for col in ("low_flow", "fdc_low", "kge_loss", "summer_min_error"):
            print(f"    {col:10s} {g[col].corr(g.q27_error, method='spearman'):+.2f}")
        print(f"  écart médian du minimum de chaque été (terme candidat) : {g.summer_min_error.median():.3f}")
        print(f"  biais signé du Q2-7 contre biais signé des jours bas : "
              f"{g.low_flow_signed.corr(g.q27_log_ratio, method='spearman'):+.2f}")
        # Part de l'écart du Q2-7 que les trois termes en place expliquent ensemble (moindres carrés).
        x = np.column_stack([np.ones(len(g)), g.low_flow, g.fdc_low, g.kge_loss])
        coef, *_ = np.linalg.lstsq(x, g.q27_error, rcond=None)
        r2 = 1 - np.var(g.q27_error - x @ coef) / np.var(g.q27_error)
        print(f"  part de la variance de l'écart du Q2-7 expliquée par les trois termes : {r2:.2f}")
    out = ".reports/q27-bench.csv"
    t.to_csv(out, index=False)
    print(f"\n{out} écrit")


if __name__ == "__main__":
    main(sys.argv[1])
