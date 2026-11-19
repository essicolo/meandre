"""Deux étés représentatifs de l'effet du versant sur l'erreur du Q7 estival."""
import argparse
import runpy
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

load_pair = runpy.run_path(str(Path(__file__).with_name("paired-recessions.py")))["load_pair"]
STYLES = {"baseline": ("Témoin", "#0072B2", "--"), "hillslope": ("Versant", "#B34E00", "-"),
          "coupling": ("Versant et couplage", "#683F83", ":")}


def plot(folder, prefix):
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), layout="constrained", sharex="col")
    for j, (region, title) in enumerate((("mont", "Montérégie"), ("outv", "Outaouais"))):
        stem = f"{prefix}-{region}"
        df = pd.read_csv(folder / f"{stem}-etes.csv", dtype={"station": str})
        df = df[(df.annee >= 2022) & (df.q7_obs > 0)].copy()
        df["error"] = abs(df.q7_sim / df.q7_obs - 1)
        by_year = df.pivot(index=["station", "annee"], columns="variante", values="error")
        effect = by_year.hillslope - by_year.baseline
        by_station = effect.groupby(level="station").median()
        station = (by_station - by_station.median()).abs().idxmin()
        years = effect.loc[station]
        year = (years - years.median()).abs().idxmin()
        for name, (label, color, style) in STYLES.items():
            dates, sites, x = load_pair(folder, f"{stem}-{name}")
            k = list(sites).index(station)
            summer = (dates.year == year) & dates.month.isin([6, 7, 8, 9])
            if name == "baseline":
                axes[0,j].plot(dates[summer], x["q_obs"][summer,k], color="#222222",
                               linewidth=1.1, label="Mesuré")
            for i, key in enumerate(("q_sim", "recharge", "q_baseflow")):
                axes[i,j].plot(dates[summer], x[key][summer,k], color=color, linestyle=style,
                               linewidth=1.6, label=label)
        axes[0,j].set_title(f"{title} · {station} · été {year}")
        axes[2,j].xaxis.set_major_locator(mdates.MonthLocator())
        axes[2,j].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        for ax in axes[:,j]:
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.22)
    for ax, text in zip(axes[:,0], ("Débit à la jauge (m³/s)", "Recharge simulée (mm/j)",
                                    "Débit de base simulé (mm/j)")):
        ax.set_ylabel(text)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    fig.supxlabel("Station et été les plus proches de l’effet médian du versant sur l’erreur relative absolue du Q7, 2022–2024.\n"
                  "Recharge et débit de base en moyenne sur le bassin amont.", fontsize=10)
    fig.savefig(folder / f"{prefix}-hydrogrammes.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefix")
    args = parser.parse_args()
    plot(args.folder, args.prefix)
