"""Sonde du gradient par blocs contre le gradient de la série entière (`probe.block_vs_series_gradient`, 2026-11-30).

À poids figés, la sonde calcule pour chaque sortie du champ spatial la dérivée de la perte par rapport au logarithme d'un multiplicateur de cette sortie, le même sur tous les tronçons et valant un au point courant, de deux façons.

(A) Comme l'optimiseur la voit : l'époque d'entraînement est déroulée par `Trainer._train_epoch` lui-même, avec son découpage, son historique détaché, sa remise à l'échelle des statistiques de séquence, ses poids de termes et ses rappels. À chaque bloc, la sonde prend le gradient de la perte du bloc pondérée par sa part de l'époque, sans rétropropagation sur les poids ni pas d'optimisation, et les somme. Les blocs que l'entraîneur écarte (sans donnée, gradient non fini, perte NaN) sont écartés de la somme.

(B) La vraie : la même fonction, un seul bloc couvrant toute la période d'entraînement, sans troncature du gradient (`tbptt_steps` mis à zéro pour la passe) ; c'est la perte de la série entière, mêmes termes et mêmes poids, rodage du premier bloc seulement.

(A') et (B'), sous `trainer.propagated_state_gradient` (2026-12-01, R694) : (A) plus, à chaque bloc gardé, la part qui passe par son état d'entrée, J_kᵀ g_k, J_k sensibilité de l'état du sol propagée d'un bloc au suivant ; (B) plus J_0ᵀ g_0 de son bloc unique, J_0 sensibilité de l'état de départ (celle de l'équilibre, ou zéro selon `trainer.propagated_state_gradient_start`). La comparaison juste est (A') contre (B') : même départ. À poids figés la récurrence est exacte ; l'écart restant vient des états non propagés (neige, gel, lacs, routage) et de l'historique détaché des statistiques de la perte.

Chaque dérivée est décomposée par terme pondéré de la perte (une rétropropagation par terme, `torch.autograd.grad` avec conservation du graphe jusqu'au dernier terme). La somme des termes est contrôlée contre la perte du bloc.

Pourquoi l'ancienne sonde par terme (`probe.terms`) échouait avec « backward through the graph a second time » : elle posait comme multiplicateur le produit `facteur fixe × feuille`, calculé UNE fois par époque. Ce produit est un nœud du graphe partagé par tous les blocs ; la rétropropagation du premier bloc, sans conservation, libère ses tenseurs sauvegardés, et le gradient par terme du deuxième bloc le retraverse. Ici les multiplicateurs sont des feuilles (valeur initiale = facteur fixe éventuel), sans nœud partagé entre blocs, et la dérivée logarithmique se lit `m · ∂L/∂m`.
"""
from __future__ import annotations

import math
from dataclasses import fields as dataclass_fields

import numpy as np
import torch

from meandre.spatial.field_network import SpatialParams
from meandre.utils import settings

# Composante de HydroLoss (clé sans le suffixe `_loss`) -> attribut du poids de la perte.
LOSS_WEIGHTS = {
    "nse": "w_nse", "pbias": "w_pbias", "dq": "w_dq", "dq_log": "w_dq_log", "fdc_bas": "w_fdc_low", "etiage": "w_low_flow",
    "summer_min": "w_summer_min", "kge": "w_kge", "mse": "w_mse", "r": "w_r", "beta": "w_beta", "gamma": "w_gamma",
    "peak_ratio": "w_peak_ratio", "recession": "w_recession", "plat": "w_flat", "nrmse": "w_nrmse", "log_nse": "w_log_nse",
    "log_mse": "w_log_mse", "peak": "w_peak", "nested": "w_nested", "snow": "w_snow", "et": "w_et", "physics": "w_physics",
}


def field_names() -> list[str]:
    return [f.name for f in dataclass_fields(SpatialParams)]


def weighted_terms(loss_fn, comps: dict, extra: dict) -> dict[str, torch.Tensor]:
    """Termes pondérés de la perte d'un bloc : composantes de la fonction de perte multipliées par leur poids, puis termes ajoutés par l'entraîneur (rappels, contraintes auxiliaires)."""
    out = {}
    for key, value in comps.items():
        if key in ("total", "total_loss") or not torch.is_tensor(value):
            continue
        name = key[:-5] if key.endswith("_loss") else key
        if name not in LOSS_WEIGHTS:
            raise KeyError(f"composante « {key} » de la perte sans poids connu de la sonde du gradient par blocs")
        w = float(getattr(loss_fn, LOSS_WEIGHTS[name], 0.0) or 0.0)
        if w != 0.0 and value.requires_grad:
            out[name] = w * value
    for name, (w, value) in extra.items():
        if w != 0.0 and torch.is_tensor(value) and value.requires_grad:
            out[name] = w * value
    return out


class _Collector:
    """Reçoit les blocs de `Trainer._train_epoch` et cumule les dérivées par terme et par sortie, par tronçon."""

    def __init__(self, trainer, leaves: dict[str, torch.Tensor], by_term: bool, label: str):
        self.trainer = trainer
        self.names = list(leaves)
        self.leaves = [leaves[k] for k in self.names]
        self.params = [p for p in trainer.model.parameters() if p.requires_grad]
        self.by_term = by_term
        self.label = label
        self.node = {}  # terme -> (n_sorties, n_troncons) float64
        self.blocks = []
        self.loss = 0.0
        self.max_residual = 0.0
        self.skip_ratio = float(settings.get("trainer.block_norm_skip_ratio") or 0.0)
        self.correction = None  # somme des J_k^T g_k des blocs gardes, (sorties, troncons), sous trainer.propagated_state_gradient
        self._norm_history: list[float] = []

    def __call__(self, *, loss_chunk, weight, comps, extra, no_data, t_start, t_end, burnin, propagation=None):
        import time
        t0 = time.perf_counter()
        record = dict(t_start=int(t_start), t_end=int(t_end), burnin=int(burnin), weight=float(weight), loss=float(loss_chunk.detach()), no_data=bool(no_data), kept=False, finite=True, norm=float("nan"), clip=float("nan"), skipped=False, terms={})
        self.loss += float(loss_chunk.detach()) * float(weight)
        if torch.isnan(loss_chunk) or not loss_chunk.requires_grad:
            self.blocks.append(record)
            return
        terms = weighted_terms(self.trainer.loss_fn, comps, extra) if self.by_term else {}
        residual = float(loss_chunk.detach()) - sum(float(v.detach()) for v in terms.values()) if self.by_term else 0.0
        self.max_residual = max(self.max_residual, abs(residual))
        if not self.by_term or abs(residual) > 1e-6 * max(1.0, abs(float(loss_chunk.detach()))):
            # Part de la perte non attribuée aux termes connus (ou décomposition éteinte) : gradient propre.
            terms["reste" if self.by_term else "total"] = loss_chunk - sum(terms.values()) if self.by_term else loss_chunk
        names = list(terms)
        block_node = {}
        param_grad = [None] * len(self.params)
        # Sensibilite propagee (trainer.propagated_state_gradient) : gradient de la perte par rapport a l'etat d'entree du bloc, somme des termes.
        state_leaves = list(propagation.starts) if propagation is not None else []
        g_state = None
        for i, name in enumerate(names):
            grads = torch.autograd.grad(terms[name] * weight, self.leaves + self.params + state_leaves, retain_graph=i < len(names) - 1, allow_unused=True)
            if state_leaves:
                g_s = torch.stack([g.detach() if g is not None else torch.zeros_like(s) for g, s in zip(grads[len(self.leaves) + len(self.params):], state_leaves)], dim=1)
                g_state = g_s if g_state is None else g_state + g_s
                grads = grads[:len(self.leaves) + len(self.params)]
            g_leaf = torch.stack([(g.detach().double() * leaf.detach().double()) if g is not None else torch.zeros(leaf.shape, dtype=torch.float64, device=leaf.device) for g, leaf in zip(grads[:len(self.leaves)], self.leaves)])
            block_node[name] = g_leaf
            for j, g in enumerate(grads[len(self.leaves):]):
                if g is not None:
                    param_grad[j] = g.detach() if param_grad[j] is None else param_grad[j] + g.detach()
        finite = all(bool(torch.isfinite(g).all()) for g in block_node.values()) and all(g is None or bool(torch.isfinite(g).all()) for g in param_grad)
        record["finite"] = finite
        # Norme du gradient des poids avant coupure, comme `clip_grad_norm_` de l'entraîneur, et facteur de coupure.
        norms = [g.norm(2.0) for g in param_grad if g is not None]
        norm = float(torch.linalg.vector_norm(torch.stack(norms), 2.0)) if norms else 0.0
        clip = min(1.0, float(self.trainer.config.grad_clip) / (norm + 1e-6))
        record["norm"], record["clip"] = norm, clip
        # L'entraineur ecarte un bloc sans donnee (le pas sur le prior seul) et un bloc au gradient non fini.
        kept = finite and not (no_data and settings.get("trainer.step_per_block"))
        record["kept"] = kept
        if kept and self.skip_ratio > 0:
            from meandre.training.trainer import block_is_aberrant
            record["skipped"] = block_is_aberrant(norm, self._norm_history, self.skip_ratio)
            if not record["skipped"]:
                self._norm_history.append(norm)
        record["terms"] = {k: v.sum(dim=1).cpu().numpy() for k, v in block_node.items()}
        if propagation is not None and g_state is not None:
            # Part de la perte qui passe par l'etat d'entree : J_k^T g_k sur les sorties du champ, puis derivee logarithmique p * dL/dp, (sorties, troncons).
            corr = (propagation.correction(g_state).double() * propagation.detached_params().double()).T.contiguous()
            record["correction"] = corr.sum(dim=1).cpu().numpy()
            if kept and bool(torch.isfinite(corr).all()):
                self.correction = corr if self.correction is None else self.correction + corr
        if kept:
            for name, g in block_node.items():
                self.node[name] = g if name not in self.node else self.node[name] + g
        self.blocks.append(record)
        print(f"[sonde-bloc-serie] {self.label} bloc {len(self.blocks) - 1} jours {t_start}-{t_end} (rodage {burnin}) : perte {record['loss']:.5f} part {weight:.4f} | {len(names)} retropropagation(s) | norme des poids {norm:.3e} coupure {clip:.3g} | {'garde' if kept else 'ECARTE'}{' (saute par la garde des blocs aberrants)' if record['skipped'] else ''} | ecart de la somme des termes {residual:.2e} | {time.perf_counter() - t0:.1f} s", flush=True)


def _run_epoch(trainer, collector, single_block: bool):
    # Meme etat de depart pour (A) et (B) : la mise en regime est rejouee en entier (sans la reprise chaude de warm_spinup_steps).
    trainer._cached_spinup_state = None
    trainer._block_probe = collector
    trainer._probe_single_block = single_block
    saved_tbptt = trainer.config.tbptt_steps
    if single_block:
        trainer.config.tbptt_steps = 0
    try:
        trainer._train_epoch()
    finally:
        trainer._block_probe = None
        trainer._probe_single_block = False
        trainer.config.tbptt_steps = saved_tbptt
        trainer.optimizer.zero_grad()


def run_probe(trainer, output: str) -> dict:
    """Déroule (A) puis (B) sur les poids courants, écrit le fichier npz et imprime le tableau ; rend les tableaux écrits."""
    n_train = trainer.train_data.train_slice.stop - trainer.train_data.train_slice.start
    if trainer.config.chunk_steps <= 0 or n_train <= trainer.config.chunk_steps:
        raise ValueError("la sonde du gradient par blocs demande un entraînement par blocs (0 < chunk_steps < longueur de la période d'entraînement)")
    # Retropropagations multiples d'une fonction compilee : sans cela elle recycle ses tampons (donated buffers).
    import torch._functorch.config as functorch_config
    functorch_config.donated_buffer = False
    encoder = trainer.model.spatial_encoder
    fixed = dict(getattr(encoder, "multipliers", None) or {})
    device = trainer.train_data.forcing.device
    n_nodes = trainer.model.n_nodes
    names = field_names()
    leaves = {}
    for name in names:
        start = fixed.get(name, 1.0)
        start = start.detach().to(device=device, dtype=torch.float32) if torch.is_tensor(start) else torch.tensor(float(start), device=device)
        leaves[name] = (torch.ones(n_nodes, device=device) * start).detach().requires_grad_(True)
    encoder.multipliers = dict(leaves)
    by_term = bool(settings.get("probe.block_vs_series_by_term"))
    trainer._cur_epoch = int(settings.get("probe.block_vs_series_epoch"))
    trainer._prepare_selection_years()
    try:
        collected = {}
        for label, single in (("A", False), ("B", True)):
            collector = _Collector(trainer, leaves, by_term, label)
            try:
                _run_epoch(trainer, collector, single)
            except Exception:
                if label == "B":
                    # (B) hors de memoire ou en echec : (A) est ecrit seul, colonnes (B) nulles et B_failed vrai.
                    print("[sonde-bloc-serie] (B) a echoue ; (A) est ecrit seul", flush=True)
                    _write({"A": collected["A"], "B": collector}, names, output, by_term, b_failed=True)
                raise
            collected[label] = collector
            if torch.cuda.is_available():
                print(f"[sonde-bloc-serie] {label} : pic de memoire de la carte {torch.cuda.max_memory_allocated() / 2**30:.2f} Go", flush=True)
                torch.cuda.reset_peak_memory_stats()
    finally:
        encoder.multipliers = fixed or None
    return _write(collected, names, output, by_term)


def _write(collected: dict, names: list[str], output: str, by_term: bool, b_failed: bool = False) -> dict:
    a, b = collected["A"], collected["B"]
    terms = sorted(set(a.node) | set(b.node))
    n_nodes = a.leaves[0].shape[0]
    zero = np.zeros((len(names), n_nodes))
    a_node = np.stack([a.node[t].cpu().numpy() if t in a.node else zero for t in terms]) if terms else np.zeros((0, len(names), n_nodes))
    b_node = np.stack([b.node[t].cpu().numpy() if t in b.node else zero for t in terms]) if terms else np.zeros((0, len(names), n_nodes))
    a_sum, b_sum = a_node.sum(axis=2), b_node.sum(axis=2)
    a_total, b_total = a_sum.sum(axis=0), b_sum.sum(axis=0)
    blocks = a.blocks
    block_total = np.stack([sum(r["terms"].values()) if r["terms"] else np.zeros(len(names)) for r in blocks])
    clip = np.array([r["clip"] for r in blocks])
    kept = np.array([r["kept"] for r in blocks])
    skipped = np.array([r["skipped"] for r in blocks])
    a_clipped = (block_total * np.where(kept, np.nan_to_num(clip), 0.0)[:, None]).sum(axis=0)
    a_clipped_unskipped = (block_total * np.where(kept & ~skipped, np.nan_to_num(clip), 0.0)[:, None]).sum(axis=0)
    out = dict(
        fields=np.array(names), terms=np.array(terms),
        A_sum=a_sum, B_sum=b_sum, A_total=a_total, B_total=b_total, A_node=a_node.astype(np.float32), B_node=b_node.astype(np.float32),
        A_clipped_total=a_clipped, A_clipped_unskipped_total=a_clipped_unskipped,
        A_loss=np.array(a.loss), B_loss=np.array(b.loss), A_max_residual=np.array(a.max_residual), B_max_residual=np.array(b.max_residual),
        block_start=np.array([r["t_start"] for r in blocks]), block_end=np.array([r["t_end"] for r in blocks]), block_burnin=np.array([r["burnin"] for r in blocks]),
        block_weight=np.array([r["weight"] for r in blocks]), block_loss=np.array([r["loss"] for r in blocks]), block_norm=np.array([r["norm"] for r in blocks]),
        block_clip=clip, block_kept=kept, block_skipped=skipped, block_no_data=np.array([r["no_data"] for r in blocks]), block_total=block_total,
        block_terms=np.stack([np.stack([r["terms"].get(t, np.zeros(len(names))) for t in terms]) if terms else np.zeros((0, len(names))) for r in blocks]) if blocks else np.zeros((0, len(terms), len(names))),
        by_term=np.array(by_term), B_failed=np.array(b_failed), step_per_block=np.array(bool(settings.get("trainer.step_per_block"))),
    )
    # Sensibilite propagee (trainer.propagated_state_gradient) : (A') = (A) + somme des J_k^T g_k ; (B') = (B) + J_0^T g_0 du bloc unique.
    propagated = bool(settings.get("trainer.propagated_state_gradient"))
    out["propagated"] = np.array(propagated)
    if propagated:
        a_corr = a.correction.cpu().numpy() if a.correction is not None else zero
        b_corr = b.correction.cpu().numpy() if getattr(b, "correction", None) is not None else zero
        out.update(A_correction_node=a_corr.astype(np.float32), B_correction_node=b_corr.astype(np.float32), A_prime_total=a_total + a_corr.sum(axis=1), B_prime_total=b_total + b_corr.sum(axis=1), block_correction=np.stack([r.get("correction", np.zeros(len(names))) for r in blocks]) if blocks else np.zeros((0, len(names))))
    np.savez_compressed(output, **out)
    print_table(out)
    print(f"[sonde-bloc-serie] ecrit : {output}", flush=True)
    return out


def _disagreement(a: float, b: float) -> tuple[int, float]:
    """Clé de tri : écart de signe d'abord (par la plus grande des deux amplitudes), puis écart d'amplitude en logarithme."""
    if a * b < 0:
        return (0, -max(abs(a), abs(b)))
    if a == 0.0 or b == 0.0:
        return (1, -max(abs(a), abs(b)))
    return (2, -abs(math.log(abs(a) / abs(b))))


def _cosine(u, v) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    return float(u @ v) / (nu * nv) if nu > 0 and nv > 0 else float("nan")


def print_table(out: dict) -> None:
    names, terms = list(out["fields"]), list(out["terms"])
    a_total, b_total = out["A_total"], out["B_total"]
    if "A_prime_total" in out:
        # Sensibilite propagee : (A') corrige contre (B') de reference, meme depart.
        ap, bp = out["A_prime_total"], out["B_prime_total"]
        print("[sonde-bloc-serie] sensibilite propagee : sortie | (A) blocs | (A') blocs corriges | (B') serie | A/B' | A'/B'", flush=True)
        for i in sorted(range(len(names)), key=lambda i: _disagreement(float(ap[i]), float(bp[i]))):
            if ap[i] == 0.0 and bp[i] == 0.0:
                continue
            flag = (" SIGNE(A)" if a_total[i] * bp[i] < 0 else "") + (" SIGNE(A')" if ap[i] * bp[i] < 0 else "")
            ra = f"{a_total[i] / bp[i]:+.3g}" if bp[i] != 0 else "inf"
            rp = f"{ap[i] / bp[i]:+.3g}" if bp[i] != 0 else "inf"
            print(f"[sonde-bloc-serie] {names[i]} | {a_total[i]:+.3e} | {ap[i]:+.3e} | {bp[i]:+.3e} | {ra} | {rp}{flag}", flush=True)
        n_sign_a = int((a_total * bp < 0).sum())
        n_sign_p = int((ap * bp < 0).sum())
        print(f"[sonde-bloc-serie] sensibilite propagee : cosinus (A)/(B') {_cosine(a_total, bp):+.3f}, (A')/(B') {_cosine(ap, bp):+.3f}, (A')/(B) {_cosine(ap, b_total):+.3f}, (B)/(B') {_cosine(b_total, bp):+.3f} ; signes opposes a (B') : (A) {n_sign_a}, (A') {n_sign_p} sur {len(names)} sorties", flush=True)
    print(f"[sonde-bloc-serie] perte : (A) somme des blocs ponderes {float(out['A_loss']):.5f} ; (B) serie entiere {float(out['B_loss']):.5f}", flush=True)
    print("[sonde-bloc-serie] derivee de la perte par rapport au logarithme d'un multiplicateur uniforme de chaque sortie du champ (negatif : augmenter la sortie fait baisser la perte) ; tri : signes opposes d'abord, puis rapport d'amplitude", flush=True)
    print("[sonde-bloc-serie] sortie | (A) blocs | (A) coupe | (B) serie | A/B | " + " | ".join(f"{t} A/B" for t in terms), flush=True)
    order = sorted(range(len(names)), key=lambda i: _disagreement(float(a_total[i]), float(b_total[i])))
    for i in order:
        a_i, b_i = float(a_total[i]), float(b_total[i])
        if a_i == 0.0 and b_i == 0.0:
            continue
        ratio = f"{a_i / b_i:+.3g}" if b_i != 0.0 else "inf"
        parts = " | ".join(f"{float(out['A_sum'][k, i]):+.2e}/{float(out['B_sum'][k, i]):+.2e}" for k in range(len(terms)))
        flag = " SIGNE" if a_i * b_i < 0 else ""
        print(f"[sonde-bloc-serie] {names[i]} | {a_i:+.3e} | {float(out['A_clipped_total'][i]):+.3e} | {b_i:+.3e} | {ratio}{flag} | {parts}", flush=True)
    for k, t in enumerate(terms):
        va, vb = out["A_sum"][k], out["B_sum"][k]
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        cos = float(va @ vb) / (na * nb) if na > 0 and nb > 0 else float("nan")
        print(f"[sonde-bloc-serie] terme {t} : norme (A) {na:.3e}, (B) {nb:.3e}, cosinus entre (A) et (B) sur les sorties {cos:+.3f}", flush=True)
    na, nb = float(np.linalg.norm(a_total)), float(np.linalg.norm(b_total))
    cos = float(a_total @ b_total) / (na * nb) if na > 0 and nb > 0 else float("nan")
    print(f"[sonde-bloc-serie] total : norme (A) {na:.3e}, (B) {nb:.3e}, cosinus {cos:+.3f}", flush=True)
