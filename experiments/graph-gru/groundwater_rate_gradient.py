"""Sonde de gradient : dans quel sens la perte d'entraînement pousse-t-elle la vitesse de vidange de la nappe, tronçon par tronçon, sans entraîner ?

La vitesse de chaque tronçon est multipliée par `facteur · exp(l)`, où `l` est un vecteur nul par tronçon qui porte le gradient. Pour chaque course, facteur et nombre de passes de mise en régime de la recette : mise en régime sur l'année de départ, passe sans gradient de `train_start` à `train_end` (états au début de chaque fenêtre, sommes des récessions de chaque fenêtre), puis, sur les fenêtres déclarées, la perte d'entraînement de `train_graph.py` (mêmes termes, mêmes poids, temps de vidange sur toute la série par les sommes des autres fenêtres) et son gradient. dL/dl > 0 : accélérer la nappe du tronçon augmente la perte, l'optimiseur la ralentit. La somme de dL/dl sur tous les tronçons est le gradient de la valeur commune `log_groundwater_rate`, paramètre libre ; le gradient de l'écart propre au tronçon passe en plus par la tangente hyperbolique, dont la pente (1 − tanh²) est écrite. `window_days` de la recette remplace celui de la configuration ; avec `continuous`, la perte est découpée en ces fenêtres mais l'état n'est jamais coupé : une seule simulation avec gradient depuis la sortie de la mise en régime, gradient exact de l'objectif d'entraînement, référence pour juger la sensibilité transportée ; 0 donne le gradient sur toute la période 2001-2018 d'un seul tenant, sans coupure de l'état, qui voit l'effet de la vitesse sur le stock hérité des années précédentes. Avec `saturated_above`, le facteur de vitesse ne s'applique qu'aux tronçons dont la position de l'écart propre dépasse ce seuil : perte et gradient si les tronçons collés à la borne rapide ralentissaient, ce que la tangente leur permet mal. Avec `gate_bias`, la porte de prise d'évaporation dans la nappe (`groundwater_et_gate`) est ajoutée au modèle chargé, de poids nuls et de ce biais, plus un logit nul par tronçon qui porte un second gradient : dL/dg > 0, ouvrir la porte du tronçon augmente la perte, l'optimiseur la fermerait ; la somme sur les tronçons est le gradient du biais commun. Avec `gate_by_month`, le logit est propre au tronçon et au mois du calendrier (douze valeurs), pour lire en quelle saison ouvrir la porte réduirait la perte ; le mois de chaque jour se déduit du décalage de la tranche de forçage que reçoit la cellule, si bien que le recalcul des points de contrôle au retour du gradient retrouve les mêmes mois. Écrit `gradient-<course>-vitesse-<f>-passes-<p>-fenetre-<jours>.npz` (par tronçon : gradient, pente de la tangente, position, et gradient de la porte si posée) et `resume.csv` (perte par terme, gradient de la valeur commune, par combinaison).

    python experiments/graph-gru/groundwater_rate_gradient.py recette.toml dossier_de_sortie
"""
import dataclasses
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_graph as tg  # noqa: E402

TERM_WEIGHT = {"debit": "flow", "vidange": "recession", "orages": "storms", "neige": "snow", "plage": "band"}


def main():
    rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["probe"]
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    root = Path(rc["data_root"])
    dev = torch.device(rc["device"])
    rows = []
    for run in map(Path, rc["runs"]):
        cfg = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        cfg["data"].update(root=str(root), auxiliary=str(root / "auxiliaires"), recession_targets=str(root / "cibles-rivieres.csv"), bench_folds=str(root / "bench-folds"))
        cfg["_groundwater_exponent"] = 1.0 / (2.0 - float(pl.read_csv(root / "cibles-rivieres.csv")["b"].median()))
        D = tg.load(cfg, "all")
        D["static_raw"] = np.load(root / "static.npy")
        D["static_raw_names"] = [d["name"] for d in json.loads((root / "static_names.json").read_text(encoding="utf-8"))]
        D["withdrawals"] = dict(np.load(root / "withdrawals.npz"))
        p = cfg["period"]
        dates = D["days"]
        i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
        i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
        i_score = int(np.searchsorted(D["dates"], np.datetime64(p["score_start"])))
        end = D["end"]
        raw = np.concatenate([D["forcing"][i_train:i_train_end:7], D["etp"][i_train:i_train_end:7, :, None]], -1)
        norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
        del raw
        # cibles, comme main() de train_graph.py
        st = D["st"]
        q_obs = st["q_obs"][:end].astype(np.float64)
        to_m3s = D["g"]["area_km2_physical"][st["station_idx"]] / 86.4
        q_mm = q_obs / to_m3s
        p_basin = tg.basin_precip(D)
        months = dates[:end].month.to_numpy()
        tr = slice(i_train, i_train_end)
        low, high, tau = tg.recession_masks(q_mm[tr], p_basin[tr], months[tr], cfg["recession"])
        storms = tg.storm_targets({"dates": D["dates"][:end], "apport": p_basin, "q_obs": q_obs}, np.arange(i_train, i_train_end), to_m3s, D["ids"])
        snow_obs, snow_nodes = tg.neisim_targets(cfg, D)
        w = cfg["loss"]
        log_band = math.log(w["band"])
        thresholds = []
        for s in range(len(D["ids"])):
            qq = q_obs[i_train:i_train_end, s]
            qq = qq[np.isfinite(qq)]
            thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
        thresholds = torch.tensor(thresholds, dtype=torch.float64)
        fit_all = torch.tensor(~D["held"]) & torch.isfinite(thresholds)
        doy = torch.tensor(dates[:end].dayofyear.to_numpy())
        winter = torch.tensor(np.isin(months, w["snow_months"]))
        q_obs_t = torch.tensor(q_obs)
        lowt, hight, taut = torch.tensor(low), torch.tensor(high), torch.tensor(tau)
        window_days = rc.get("window_days", cfg["training"]["window_days"])  # 0 : gradient sur toute la période d'entraînement d'un seul tenant, état jamais coupé (gradient de référence)
        if window_days > 0:
            starts = list(range(i_score, i_train_end, window_days))
            if len(starts) > 1 and i_train_end - starts[-1] < window_days // 2:
                starts.pop()
            spans = list(zip(starts, starts[1:] + [i_train_end]))
        else:
            spans = [(i_train, i_train_end)]
        chosen = range(len(spans)) if rc["windows"] == "all" else rc["windows"]
        continuous = bool(rc.get("continuous", False)) and window_days > 0  # vrai : perte découpée en fenêtres, mais état jamais coupé (gradient exact de l'objectif d'entraînement)
        step = rc.get("rate_sensitivity_step", 0.0)  # > 0 : sensibilité de l'état à la vitesse transportée d'une fenêtre à l'autre, comme `rate_sensitivity_step` de l'entraînement

        model = tg.GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
        loaded = model.load_state_dict(torch.load(run / f"modele-e{rc['epoch']:02d}.pt", map_location=dev), strict=False)
        assert not loaded.unexpected_keys, loaded.unexpected_keys
        model.eval()
        gate = {"logit": None, "day": 0, "precip": None}
        by_month = bool(rc.get("gate_by_month", False))
        month_of_day = torch.tensor(D["days"].month.to_numpy() - 1, device=dev)
        if "gate_bias" in rc:  # porte ajoutée : sortie de plus de la GRU, poids nuls, biais déclaré, plus un logit par tronçon qui porte le gradient
            assert not model.cell.config.groundwater_et_gate, "le modèle chargé a déjà la porte : la sortie ajoutée ne serait pas celle que lit la cellule"
            head = model.cell.gate_head
            gated = torch.nn.Linear(head.in_features, head.out_features + 1).to(dev)
            with torch.no_grad():
                gated.weight.zero_()
                gated.weight[:-1].copy_(head.weight)
                gated.bias[:-1].copy_(head.bias)
                gated.bias[-1] = rc["gate_bias"]

            class GateWithLogit(torch.nn.Module):
                def forward(self, hidden):
                    g = gated(hidden)
                    if by_month:
                        extra = gate["logit"][:, month_of_day[gate["day"]]]
                        gate["day"] += 1
                    else:
                        extra = gate["logit"]
                    return torch.cat([g[:, :-1], g[:, -1:] + extra[:, None]], dim=1)
            model.cell.gate_head = GateWithLogit()
            base_run = model.cell.run

            def dated_run(stores, precip, *a, **k):  # premier jour de la tranche, lu dans le décalage de la vue du forçage du lot
                gate["day"] = (precip.storage_offset() - gate["precip"].storage_offset()) // gate["precip"].stride(0)
                return base_run(stores, precip, *a, **k)
            model.cell.run = dated_run
            model.cell.config = dataclasses.replace(model.cell.config, groundwater_et_gate=True)
        if model.use_basin_codes:
            model.code_active.copy_(fit_all.to(model.code_active.device))
            model.code_keep = None
        c = model.cell.config
        rate_ref = c.groundwater_baseflow_ref_mm_day / c.groundwater_storage_ref_mm ** c.groundwater_exponent
        base_laws = model.cell.static_laws
        scale = {"factor": 1.0, "log": None}

        def scaled_laws(*a, **k):  # vitesse multipliée par facteur · exp(l), l nul qui porte le gradient
            laws = base_laws(*a, **k)
            laws.groundwater_rate = laws.groundwater_rate * scale["factor"] * torch.exp(scale["log"])
            return laws
        model.cell.static_laws = scaled_laws
        n_all = D["g"]["topo_order"].shape[0]
        batches = tg.make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(cfg["training"]["seed"]), train_only=True)
        for f in rc["rate_factors"]:
            for passes in rc["spinup_passes"]:
                t0 = time.time()
                scale["factor"] = f
                grad = np.zeros(n_all)
                grad_gate = np.zeros((n_all, 12) if by_month else n_all)
                slope = np.full(n_all, np.nan)
                position = np.full(n_all, np.nan)
                terms_sum, n_windows = {}, 0
                for group_ids in batches:
                    b = tg.Batch(cfg, D, group_ids, dev, norm)
                    scale["log"] = torch.zeros(b.n, device=dev)
                    if "gate_bias" in rc:
                        gate["logit"] = torch.zeros((b.n, 12) if by_month else b.n, device=dev)
                        gate["precip"] = b.precip
                    with torch.no_grad():
                        laws = base_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
                        th = (torch.log(laws.groundwater_rate / rate_ref) - model.cell.log_groundwater_rate) / c.groundwater_rate_log_range
                        position[b.global_nodes] = th.cpu().numpy()
                        if "saturated_above" in rc:  # facteur appliqué aux seuls tronçons dont l'écart propre dépasse ce seuil, les autres gardent leur vitesse
                            scale["factor"] = torch.where(th > rc["saturated_above"], torch.full_like(th, f), torch.ones_like(th))
                        else:
                            scale["factor"] = f
                        slope[b.global_nodes] = (1.0 - th ** 2).cpu().numpy()
                    snow_sel = np.flatnonzero(np.isin(b.global_nodes, snow_nodes))
                    snow_cols = np.searchsorted(snow_nodes, b.global_nodes[snow_sel]) if snow_sel.size else np.array([], int)
                    keep_snow = torch.tensor(snow_sel, device=dev) if snow_sel.size else None
                    stations = b.stations
                    fit = fit_all[stations]
                    # passe sans gradient : état au début de chaque fenêtre, sommes des récessions de chaque fenêtre
                    if step > 0:
                        state, sensitivity = tg.spinup_sensitivity(model, b, i_train, passes, step)
                    else:
                        state, sensitivity = tg.spinup(model, b, i_train, passes), None
                    spin_state, spin_sens = state, sensitivity
                    with torch.no_grad():
                        if window_days > 0:
                            start_state = state
                            _, _, state, _ = tg.simulate(model, b, i_train, i_score, state=state, grad=False)
                            if sensitivity is not None:
                                sensitivity = tg.advance_sensitivity(model, b, i_train, i_score, start_state, state, sensitivity, step)
                        states, sums, senses = [], [], []
                        for a_, z_ in spans:
                            states.append(tuple(s_.detach() for s_ in state))
                            senses.append(sensitivity)
                            start_state = states[-1]
                            q_sim, _, state, _ = tg.simulate(model, b, a_, z_, state=state, grad=False)
                            if sensitivity is not None:
                                sensitivity = tg.advance_sensitivity(model, b, a_, z_, start_state, state, sensitivity, step)
                            ws = []
                            tg.recession_term(q_sim.double().cpu() / torch.tensor(to_m3s[stations]), lowt[a_ - i_train:z_ - i_train, stations], hight[a_ - i_train:z_ - i_train, stations], taut[:, stations], fit, band=log_band, sums=ws)
                            sums.append(torch.stack(ws))
                    scale["log"].requires_grad_(True)
                    leaves = [scale["log"]]
                    if "gate_bias" in rc:
                        gate["logit"].requires_grad_(True)
                        leaves.append(gate["logit"])
                    def window_loss(q_sim, snow, a_, z_, si):  # perte d'entraînement de la fenêtre si, comme train_graph.py
                        q_sim = q_sim.double().cpu()
                        terms = {}
                        s0 = max(i_score, a_)
                        if bool(fit.any()):
                            terms["debit"] = tg.training_loss(q_obs_t[s0:z_][:, stations][:, fit], q_sim[s0 - a_:][:, fit], doy[s0:z_], thresholds[stations][fit])
                            sim_mm = q_sim / torch.tensor(to_m3s[stations])
                            carried = sum(m_ for k_, m_ in enumerate(sums) if k_ != si) if len(sums) > 1 else None
                            terms["vidange"], _, terms["plage"] = tg.recession_term(sim_mm, lowt[a_ - i_train:z_ - i_train, stations], hight[a_ - i_train:z_ - i_train, stations], taut[:, stations], fit, band=log_band, carried=carried)
                            full = torch.zeros(z_ - a_, len(D["ids"]), dtype=torch.float64)
                            full[:, stations] = sim_mm
                            fit_full = torch.zeros(len(D["ids"]), dtype=torch.bool)
                            fit_full[stations] = fit
                            st_terms = tg.storm_term(full, tg.storms_in(storms, a_ - i_train, z_ - i_train), fit_full, band=log_band)
                            terms["orages"] = st_terms["sig_orages"] if torch.isfinite(st_terms["sig_orages"]) else q_sim.new_tensor(0.0)
                            if torch.isfinite(st_terms["orages_hors_bande"]):
                                terms["plage"] = terms["plage"] + st_terms["orages_hors_bande"]
                        if snow_sel.size:
                            obs = torch.tensor(snow_obs[a_:z_][:, snow_cols], device=dev)
                            ok = torch.isfinite(obs) & winter[a_:z_].to(dev)[:, None]
                            terms["neige"] = torch.where(ok, (snow - torch.nan_to_num(obs)).abs(), 0.0).sum() / torch.clamp(torch.where(ok, obs, 0.0).sum(), min=1.0)
                        return sum(w["w_" + TERM_WEIGHT[k]] * v.to(dev) for k, v in terms.items()), terms

                    if continuous:  # une seule simulation avec gradient depuis la sortie de la mise en régime, perte découpée en fenêtres : gradient exact de l'objectif par fenêtres, sans coupure de l'état
                        q_all, snow_all, _, _ = tg.simulate(model, b, i_train, i_train_end, state=spin_state, keep_snow=keep_snow, start_sensitivity=spin_sens)
                        parts = [window_loss(q_all[a_ - i_train:z_ - i_train], snow_all[a_ - i_train:z_ - i_train], a_, z_, si) for si, (a_, z_) in enumerate(spans) if si in chosen]
                        work = [(sum(l_ for l_, _ in parts), {k: sum(tt[k] for _, tt in parts if k in tt) for k in set().union(*(tt.keys() for _, tt in parts))}, len(parts))]
                    else:
                        work = None
                    for si in ([None] if continuous else chosen):
                        if continuous:
                            loss, terms, count = work[0]
                        else:
                            a_, z_ = spans[si]
                            q_sim, snow, _, _ = tg.simulate(model, b, a_, z_, state=states[si], keep_snow=keep_snow, start_sensitivity=senses[si])
                            loss, terms = window_loss(q_sim, snow, a_, z_, si)
                            count = 1
                        g_ = torch.autograd.grad(loss, leaves)
                        grad[b.global_nodes] += g_[0].cpu().numpy()
                        if len(g_) > 1:
                            grad_gate[b.global_nodes] += g_[1].cpu().numpy()
                        for k, v in terms.items():
                            terms_sum[k] = terms_sum.get(k, 0.0) + float(v.detach())
                        terms_sum["perte"] = terms_sum.get("perte", 0.0) + float(loss.detach())
                        n_windows += count
                    print(f"  lot de {b.n} tronçons : {time.time() - t0:.0f} s depuis le début de la combinaison", flush=True)
                    del b
                name = f"{run.name}-vitesse-{f:g}-passes-{passes}-fenetre-{window_days}" + (f"-sensibilite-{step:g}" if step > 0 else "") + (f"-porte-{rc['gate_bias']:g}" if "gate_bias" in rc else "") + ("-mois" if by_month else "") + ("-continu" if continuous else "") + (f"-au-dela-{rc['saturated_above']:g}" if "saturated_above" in rc else "")
                extra = (dict(grad_gate=grad_gate.sum(1), grad_gate_month=grad_gate) if by_month else dict(grad_gate=grad_gate)) if "gate_bias" in rc else {}
                np.savez_compressed(out / f"gradient-{name}.npz", grad=grad, slope=slope, position=position, station_ids=np.array(D["ids"]), station_idx=st["station_idx"], **extra)
                gate_cols = dict(gradient_porte=float(grad_gate.sum()), part_troncons_porte_ouverte=float(np.mean(grad_gate.reshape(n_all, -1).sum(1)[np.isfinite(position)] < 0)), **({f"gradient_porte_mois_{m + 1}": float(grad_gate[:, m].sum()) for m in range(12)} if by_month else {})) if "gate_bias" in rc else {}
                row = dict(course=run.name, facteur=f, passes=passes, jours_par_fenetre=window_days, pas_sensibilite=step, fenetres=n_windows, gradient_valeur_commune=float(grad.sum()), part_troncons_vers_rapide=float(np.mean(grad[np.isfinite(position)] < 0)), **gate_cols, secondes=time.time() - t0, memoire_go=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0, **{k: v / n_windows for k, v in terms_sum.items()})
                rows.append(row)
                pd.DataFrame(rows).to_csv(out / "resume.csv", index=False)
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        model.cell.static_laws = base_laws


if __name__ == "__main__":
    main()
