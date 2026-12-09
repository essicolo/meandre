# Décomposition des décrues de temps sec : part de l'écoulement de surface (aire saturée, horizon) et de l'écoulement de la zone saturée, et constante de décroissance de chacun, jours d'été sans pluie notable.
import sys, numpy as np
D = np.load("/root/data/bassins-quebec-v2-siigsol.npz", allow_pickle=True)
dates = D["dates"].astype("datetime64[D]"); ids_all = list(D["station_ids"])
for arm in sys.argv[1:]:
    S = np.load(f"/root/out/{arm}/series-it0020.npz", allow_pickle=True)
    print(arm, [k for k in S.files][:20])
    ids = list(S["station_ids"]); idx = [ids_all.index(i) for i in ids]
    qs, qb = S["q_surface"].astype(float), S["q_base"].astype(float)
    d = S["dates"].astype("datetime64[D]"); n = len(d)
    pos = np.searchsorted(dates, d); a = D["apport"][pos][:, idx].astype(float)
    print("  jours", n, d[0], d[-1], "forme", qs.shape)
    month = (d.astype("datetime64[M]").astype(int) % 12) + 1
    dry = np.zeros_like(a, bool)
    for k in range(3, n):
        dry[k] = (a[k-3:k+1].sum(0) < 1.0)
    summer = np.isin(month, [7, 8, 9])[:, None] & dry
    share = np.where(summer, qs / np.maximum(qs + qb, 1e-9), np.nan)
    print("  part de surface en été sec, médiane des bassins", np.round(np.nanmedian(np.nanmedian(share, 0)), 3))
    for name, q in (("surface", qs), ("zone saturee", qb), ("total colonne", qs + qb), ("debit simule route", S["q_sim"].astype(float)), ("debit observe", S["q_obs"].astype(float))):
        r = np.where(summer[1:] & summer[:-1] & (q[1:] > 0) & (q[:-1] > 0), np.log(np.maximum(q[1:], 1e-12) / np.maximum(q[:-1], 1e-12)), np.nan)
        tau = -1 / np.nanmedian(r, 0)
        print("  constante de décroissance", name, "j, médiane des bassins", np.round(np.nanmedian(tau[np.isfinite(tau) & (tau > 0)]), 1))
    names = list(D["attribute_names"]); A = D["attributes"][idx]
    fwat = A[:, names.index("f_water")]; fw = fwat + A[:, names.index("impervious")]
    etp = D["etp"][pos][:, idx].astype(float)
    land = qs + qb
    gross = (1 - fw) * land + fw * a
    evap = fwat * etp
    print("  fraction d'eau libre, médiane", np.round(np.median(fwat), 3), "90e centile", np.round(np.percentile(fwat, 90), 3))
    ratio = np.where(summer, evap / np.maximum(gross, 1e-9), np.nan)
    print("  évaporation de l'eau libre sur écoulement brut, été sec, médiane des bassins", np.round(np.nanmedian(np.nanmedian(ratio, 0)), 2))
    net = np.clip(gross - evap, 0, None)
    print("  jours d'été sec à écoulement net nul, médiane des bassins", np.round(np.nanmedian(np.nanmean(np.where(summer, net <= 1e-9, np.nan), 0)), 3))
    for name, q in (("brut sans évaporation de l'eau libre", gross), ("net", net)):
        r = np.where(summer[1:] & summer[:-1] & (q[1:] > 0) & (q[:-1] > 0), np.log(np.maximum(q[1:], 1e-12) / np.maximum(q[:-1], 1e-12)), np.nan)
        tau = -1 / np.nanmedian(r, 0)
        print("  constante de décroissance", name, "j", np.round(np.nanmedian(tau[np.isfinite(tau) & (tau > 0)]), 1))
