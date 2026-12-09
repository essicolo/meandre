"""Bulletin auxiliaire d'un bras de calage, sur les stations jamais vues : séries des trois plis réunies (chaque station prise dans le pli qui l'écartait), puis part ruisselée des orages, temps de vidange de temps sec, baisse et amplitude de la nappe aux puits, part saturée de temps sec contre milieux humides et eau libre cartographiés, évapotranspiration contre apport moins débit observé, et perte de débit par terme. Usage : python bulletin.py bassins.npz dossier_sorties iteration bras [bras ...] ; un bras « nom » lit nom_0, nom_1, nom_2 et nom_tous."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/root/code4/experiments/water-table-column")
from fit_hillslope import signature_targets, signature_terms, storm_targets, storm_term, wet_prior_term, well_series_targets, well_series_term

D0 = dict(np.load(sys.argv[1], allow_pickle=True))
out_dir, it = Path(sys.argv[2]), int(sys.argv[3])
names = [str(c) for c in D0["attribute_names"]]
all_ids = [str(s) for s in D0["station_ids"]]
G = np.load(Path(sys.argv[1]).parent / "grace-bassins.npz", allow_pickle=True)
gid = [str(s) for s in G["station_ids"]]
gm = pd.PeriodIndex(G["months"], freq="M")
E = np.load(Path(sys.argv[1]).parent / "ecostress-bassins.npz", allow_pickle=True)
eid = [str(s) for s in E["station_ids"]]
from scipy.stats import spearmanr
rows = []
KEYS = ("q_sim", "etr", "saturated_fraction", "water_table_depth", "q_surface", "q_base")
for arm in sys.argv[4:]:
    parts, z0 = {}, None
    for f in (0, 1, 2):
        v = pd.read_csv(out_dir / f"{arm}_{f}" / f"validation-it{it:04d}.csv", index_col=0)
        z = np.load(out_dir / f"{arm}_{f}" / f"series-it{it:04d}.npz", allow_pickle=True)
        z0 = z0 or z
        parts[f] = (v, z)
    ids = [str(s) for s in z0["station_ids"]]
    held_fold = np.full(len(ids), -1)
    for f, (v, z) in parts.items():
        held_fold[v.loc[ids, "ecartee"].to_numpy().astype(bool)] = f
    for label, pick in (("jamais vues", held_fold), ("calage complet", None)):
        if pick is None:
            z = np.load(out_dir / f"{arm}_tous" / f"series-it{it:04d}.npz", allow_pickle=True)
            v = pd.read_csv(out_dir / f"{arm}_tous" / f"validation-it{it:04d}.csv", index_col=0)
            keep = np.ones(len(ids), bool)
            ser = {k: z[k] for k in KEYS}
            loss = v.drop(columns="ecartee")
        else:
            keep = pick >= 0
            ser = {k: np.full(z0[k].shape, np.nan) for k in KEYS}
            loss_parts = []
            for f, (v, z) in parts.items():
                m = pick == f
                for k in ser:
                    ser[k][:, m] = z[k][:, m]
                loss_parts.append(v[v.ecartee.astype(bool)].drop(columns="ecartee"))
            loss = pd.concat(loss_parts)
        loss = loss[np.isfinite(loss.sum(1))]
        sel = [all_ids.index(s) for s in ids]
        D = dict(D0)
        for k in ("station_ids", "attributes", "area_km2"):
            D[k] = D0[k][sel]
        for k in ("apport", "etp", "q_obs"):
            D[k] = D0[k][:, sel]
        dates = pd.DatetimeIndex(D["dates"])
        to = D["area_km2"] * 1000.0 / 86400.0
        fit = torch.tensor(keep)
        r = {"bras": arm, "stations": label, "n": int(keep.sum()), "perte_debit": loss.sum(1).mean()}
        for c in loss.columns:
            r["perte_" + c] = loss[c].mean()
        q_mm = np.nan_to_num(ser["q_sim"] / to, nan=0.0)
        per = np.flatnonzero((dates >= "2019-01-01") & (dates <= "2021-12-31"))
        st = storm_targets(D, per, to, ids)
        o = storm_term(torch.tensor(q_mm[per]), st, fit)
        r.update({"orages_10_20": o.get("orages_rapport_c0"), "orages_20_35": o.get("orages_rapport_c1"), "orages_35_55": o.get("orages_rapport_c2"), "orages_55_plus": o.get("orages_rapport_c3"), "orages_sec": o.get("orages_rapport_sec"), "orages_humide": o.get("orages_rapport_humide"), "ecart_orages": float(o["sig_orages"])})
        per = np.flatnonzero((dates >= "2015-01-01") & (dates <= "2021-12-31"))
        sig = signature_targets(D, per, to, Path(sys.argv[1]).parent, ids)
        depth = torch.tensor(np.nan_to_num(ser["water_table_depth"][per], nan=1.0))
        t = signature_terms(torch.tensor(q_mm[per]), depth, sig, fit, "top")
        rec = (sig["has_rec"] & fit).numpy()
        wells = (sig["has_well"] & fit).numpy()
        r.update({"vidange_bas_j": t["tau_bas_sim_j"], "vidange_bas_obs_j": float(np.median(sig["tau_low"].numpy()[rec])), "vidange_haut_j": t["tau_haut_sim_j"], "vidange_haut_obs_j": float(np.median(sig["tau_high"].numpy()[rec])), "n_puits": int(wells.sum())})
        if wells.any():
            r.update({"baisse_puits_mm_j": t.get("baisse_puits_sim_mm_j"), "baisse_puits_obs_mm_j": float(np.median(sig["well_drop"].numpy()[wells])), "amplitude_m": t.get("amplitude_nappe_sim_m"), "amplitude_obs_m": float(np.nanmedian(sig["well_amplitude"].numpy()[wells]))})
        mapped = torch.tensor(D["attributes"][:, names.index("f_wetland")] + D["attributes"][:, names.index("f_water")])
        wp = wet_prior_term(torch.tensor(np.nan_to_num(ser["saturated_fraction"][per], nan=0.0)), sig, mapped, fit)
        r["sature_sec_sur_carte"], r["correlation_sature_carte"] = wp["part_saturee_seche_sur_cartographiee"], wp["correlation_sature_carte"]
        ws = well_series_targets(Path(sys.argv[1]).parent / "puits-series.npz", dates, per, ids)
        lower = np.clip(D["attributes"][:, names.index("twi_part_sup_10")], 0.05, 0.5)
        n_pos = ser["water_table_depth"].shape[2]
        share = torch.tensor(np.stack([lower, 1.0 - lower], 1) if n_pos == 2 else np.full((len(ids), n_pos), 1.0 / n_pos))
        wt = well_series_term(depth, share, ws, fit)
        r["correlation_puits"], r["n_couples_puits"], r["puits_variations_sim_sur_obs"], r["correlation_variations_puits"] = wt["correlation_puits"], wt["n_puits_forme"], wt["puits_variations_sim_sur_obs"], wt["correlation_variations_puits"]
        months = dates.to_period("M")
        r_all, r_sum = [], []
        for k in np.flatnonzero(keep):
            col = np.cumsum(np.nan_to_num(D["apport"][:, k].astype(float) - ser["etr"][:, k] - ser["q_surface"][:, k] - ser["q_base"][:, k]))
            tot = pd.Series(col + G["swe_mm"][:, gid.index(ids[k])], index=dates).groupby(months).mean()
            obs = pd.Series(G["tws_mm"][:, gid.index(ids[k])], index=gm)
            both = pd.concat([tot.rename("sim"), obs[~obs.index.duplicated()].rename("obs")], axis=1).dropna()
            both = both[(both.index.year >= 2015) & (both.index.year <= 2021)]
            if len(both) < 24:
                continue
            su = both[(both.index.month >= 6) & (both.index.month <= 10)]
            r_all.append(np.corrcoef(both.sim, both.obs)[0, 1]); r_sum.append(np.corrcoef(su.sim, su.obs)[0, 1])
        r["grace_correlation"], r["grace_correlation_juin_octobre"] = float(np.median(r_all)), float(np.median(r_sum))
        rs, ms, mo = [], [], []
        for k in np.flatnonzero(keep):
            o = E["et_mm"][:, eid.index(ids[k])]
            m = np.isfinite(o) & np.isfinite(ser["etr"][:, k])
            if m.sum() >= 10:
                rs.append(np.corrcoef(ser["etr"][m, k], o[m])[0, 1]); ms.append(ser["etr"][m, k].mean()); mo.append(o[m].mean())
        r["ecostress_correlation_jours"], r["ecostress_rang_entre_bassins"], r["ecostress_bassins"] = float(np.median(rs)), float(spearmanr(ms, mo)[0]), len(rs)
        qo = D["q_obs"][per] / to
        full = np.isfinite(qo) & np.isfinite(ser["etr"][per])
        n = full.sum(0)
        good = (n > 3 * 365) & keep
        e_sim = np.where(full, ser["etr"][per], 0.0).sum(0)[good] / n[good] * 365.25
        e_obs = np.where(full, D["apport"][per] - qo, 0.0).sum(0)[good] / n[good] * 365.25
        r.update({"etr_mm_an": float(np.median(e_sim)), "apport_moins_debit_mm_an": float(np.median(e_obs))})
        j = pd.read_csv(out_dir / f"{arm}_tous" / "journal.csv")
        last = j[j.iteration == it].iloc[-1] if (j.iteration == it).any() else j.iloc[-1]
        for c in ("echelle_saturee_m", "kc", "porosite_drainage", "k_aquifere_m_s", "delai_j"):
            if c in last:
                r[c] = float(last[c])
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(out_dir / f"bulletin-it{it:04d}.csv", index=False)
pd.set_option("display.width", 250)
print(R.T.to_string(float_format=lambda v: f"{v:.3g}"))
