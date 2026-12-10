"""Lecture d'un débit en score normal dans l'enveloppe de la tête de quantiles, et retour au débit ; minimum du débit moyen sur 7 jours.

L'enveloppe d'un jour et d'une station est le logarithme des sept quantiles, médiane comprise, relié linéairement par morceaux aux quantiles normaux de leurs niveaux et prolongé au-delà des extrêmes par les pentes des segments extérieurs. Le score vaut 0 à la médiane et ±1,645 aux quantiles 0,05 et 0,95.
"""
import numpy as np
from scipy.stats import norm


class Envelope:
    """Enveloppe lue dans un fichier `stations-quantiles-*.npz` de la tête."""

    def __init__(self, z_in):
        self.sim = z_in["q_sim"].astype(np.float64)
        self.obs = z_in["q_obs"].astype(np.float64)
        taus = np.asarray(z_in["taus"], np.float64)
        n_low = int((taus < 0.5).sum())
        quant = self.sim[..., None] + z_in["q_quantiles"].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.log_q = np.log(np.concatenate([quant[..., :n_low], self.sim[..., None], quant[..., n_low:]], axis=2))
        self.z_knots = norm.ppf(np.sort(np.concatenate([taus, [0.5]])))
        self.n_seg = len(self.z_knots) - 1
        self.valid = np.all(np.isfinite(self.log_q), axis=2) & np.all(np.diff(self.log_q, axis=2) > 0, axis=2)

    def to_score(self, log_value):
        """Score normal d'un logarithme de débit, (jours, stations)."""
        idx = np.clip((self.log_q < log_value[..., None]).sum(2) - 1, 0, self.n_seg - 1)
        lo = np.take_along_axis(self.log_q, idx[..., None], 2)[..., 0]
        hi = np.take_along_axis(self.log_q, idx[..., None] + 1, 2)[..., 0]
        return self.z_knots[idx] + (log_value - lo) / (hi - lo) * (self.z_knots[idx + 1] - self.z_knots[idx])

    def obs_scores(self):
        """Scores des débits observés, NaN là où l'observé ou l'enveloppe manque."""
        ok = np.isfinite(self.obs) & (self.obs > 0) & self.valid
        score = np.full(self.obs.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            score[ok] = self.to_score(np.log(np.where(ok, self.obs, 1.0)))[ok]
        return score

    def to_flow(self, score, rows, cols=slice(None)):
        """Débit de scores normaux (membres, jours, stations) dans l'enveloppe des jours `rows` et des stations `cols`."""
        sub = self.log_q[rows][:, cols]
        idx = np.clip(np.searchsorted(self.z_knots, score) - 1, 0, self.n_seg - 1)
        lq = np.broadcast_to(sub[None], score.shape + (len(self.z_knots),))
        lo = np.take_along_axis(lq, idx[..., None], -1)[..., 0]
        hi = np.take_along_axis(lq, idx[..., None] + 1, -1)[..., 0]
        w = (score - self.z_knots[idx]) / (self.z_knots[idx + 1] - self.z_knots[idx])
        return np.exp(lo + w * (hi - lo))


def q7min(series, mask):
    """Minimum du débit moyen sur 7 jours consécutifs, tous mesurés, sur les jours `mask` (axe des jours avant-dernier) ; NaN sans fenêtre complète."""
    sub = series[..., mask, :]
    present = np.isfinite(sub)
    c = np.cumsum(np.where(present, sub, 0.0), axis=-2)
    n = np.cumsum(present, axis=-2)
    pad = lambda a: np.concatenate([np.zeros_like(a[..., :1, :]), a[..., :-7, :]], axis=-2)
    roll = (c[..., 6:, :] - pad(c)) / 7.0
    complete = (n[..., 6:, :] - pad(n)) == 7
    with np.errstate(invalid="ignore"):
        return np.where(complete.any(axis=-2), np.where(complete, roll, np.inf).min(axis=-2), np.nan)


def crps(ens, y):
    """CRPS d'un ensemble `ens` (membres,) pour l'observé `y`."""
    return np.abs(ens - y).mean() - 0.5 * np.abs(ens[:, None] - ens[None, :]).mean()


def rank_summary(table):
    """Parts de l'observé sous et au-dessus de tous les membres, écart moyen des parts de rangs à l'attendu, CRPS, par générateur et grandeur."""
    rows = []
    for (gen, qty), g in table.groupby(["generateur", "grandeur"]):
        m = int(g["membres"].iloc[0])
        assert (g["membres"] == m).all(), f"{gen} : nombre de membres variable"
        share = np.bincount(g["rang"], minlength=m + 1) / len(g)
        rows.append({"generateur": gen, "grandeur": qty, "annees_stations": len(g), "sous_membres": round(100 * share[0], 1), "sur_membres": round(100 * share[-1], 1), "attendu_chaque_cote": round(100 / (m + 1), 1), "ecart_rangs": round(float(100 * np.abs(share - 1 / (m + 1)).mean()), 2), "crps": round(float(g["crps"].mean()), 4), "erreur_deterministe": round(float(g["deterministe"].abs().mean()), 4)})
    return rows
