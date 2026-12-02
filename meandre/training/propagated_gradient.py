"""Sensibilité de l'état du sol propagée d'un bloc au suivant (`trainer.propagated_state_gradient`), 2026-12-01, registre R694.

Motif (R690). L'entraînement par blocs fait un pas d'Adam par bloc et détache l'état entre deux blocs : le gradient du bloc k ignore que son état d'entrée S_k dépend des paramètres. La sonde du gradient par blocs contre la série entière (meandre/probes/block_vs_series.py) le mesure au Saint-Laurent sud-ouest : cosinus 0,848 avec le rodage, 0,526 sans, signes faux sur la rétention et le stock profond. La correction par l'équilibre (equilibrium_gradient.py) ne porte que la sensibilité de l'équilibre et n'arrête pas le saut.

Remède. Le sol d'un tronçon ne dépend que de son forçage et de ses propres sorties du champ p (n, P). La sensibilité J_k = dS_k/dp de son état (n, m, P), m états, suit une récurrence exacte (apprentissage récurrent en temps réel, restreint au tronçon) :

J_{k+1} = A_k J_k + B_k, avec A_k = ∂S_{k+1}/∂S_k (n, m, m) et B_k = ∂S_{k+1}/∂p (n, m, P),

calculées sur le graphe du bloc k par m rétropropagations de l'état de fin de bloc (une par état, tous les tronçons à la fois). J_0 est la sensibilité de l'équilibre du départ, (I − A)⁻¹ B sur le cycle de la mise à l'équilibre, ou zéro. Le gradient du bloc reçoit, en plus du gradient direct, J_kᵀ g_k, où g_k = ∂L_k/∂S_k (état d'entrée en feuille) ; cette part, exprimée sur les sorties du champ, est rétropropagée à travers le seul champ spatial jusqu'à ses poids, avant le pas du bloc.

Le même graphe sert trois fois : les m produits vecteur-jacobienne de l'état de fin (graphe gardé), puis la rétropropagation de la perte, qui le libère et dépose g_k sur les feuilles de l'état. Le recalcul par segments (compute.gradient_segments) s'applique à chacune.

État des tranches (2026-12-01, R695). Sous column.deep_slices, l'eau des couches 2 et 3 vit dans les teneurs des N tranches, (n, N), dans l'état interne de la colonne (`HydrotelColumn._aux.slices`) et non dans HydroState ; theta2 et theta3 n'en sont que les moyennes, et l'état d'entrée n'agit sur les tranches que par l'écart (theta2 − moyenne des tranches), réparti uniformément sur les tranches. Sans l'état « slices » dans `trainer.propagated_state_gradient_states`, la récurrence ne porte donc qu'une projection de rang deux de la sensibilité du sol profond. Avec lui, chaque tranche est un état de plus (m = états de HydroState + N), avec sa rétropropagation, et ses feuilles sont posées par le crochet `slices_start_hook` de la colonne (equilibrium_gradient.SliceLeaves).

Approximations. (1) À l'entraînement, J est porté à travers des poids qui changent à chaque pas : A_k et B_k sont celles des poids du bloc k, J_k mêle les poids des blocs précédents (exact à poids figés, comme dans la sonde). (2) Les états hors HydroState (neige, gel, milieux humides, lacs, routage) et l'historique des débits de la perte restent détachés entre blocs. (3) Les paramètres hors du champ spatial ne reçoivent pas la correction. (4) Le bloc n'est pas tronqué à l'intérieur (tbptt_steps ignoré sous le réglage) : une coupure dans le bloc couperait A_k.
"""
from __future__ import annotations

import torch

from meandre.utils import settings
from torch import Tensor

from meandre.training.equilibrium_gradient import SliceLeaves, expanded_names, leaf_state, node_jacobians, split_fields


class PropagatedSensitivity:
    """Sensibilité J (n, m, P) de l'état du sol aux sorties du champ, portée d'un bloc d'entraînement au suivant."""

    def __init__(self, fields: list[str], J0: Tensor | None = None, n_slices: int = 0):
        self.declared = list(fields)
        self.hydro_fields, self.with_slices = split_fields(self.declared)
        # Noms des m colonnes de J : etats de HydroState, puis une colonne par tranche.
        self.fields = expanded_names(self.declared, n_slices)
        self.J = J0
        self.params: Tensor | None = None
        self._hydro_starts: list[Tensor] | None = None
        self._slices: SliceLeaves | None = None
        self._previous_end: list[Tensor] | None = None
        self.A: Tensor | None = None
        self.B: Tensor | None = None
        self.passing: list[bool] | None = None
        # continuity : plus grand ecart entre l'etat de fin d'un bloc et l'etat d'entree du suivant, par colonne de J (0 attendu).
        self.stats = {"blocks": 0, "non_finite_nodes": 0, "ratios": [], "seconds_jacobians": 0.0, "continuity": 0.0}

    @property
    def starts(self) -> list[Tensor] | None:
        """Feuilles de l'état d'entrée du bloc, dans l'ordre des colonnes de J."""
        if self._hydro_starts is None:
            return None
        return self._hydro_starts + (self._slices.starts() if self._slices is not None else [])

    def begin_block(self, model, state):
        """État d'entrée en feuilles pour les champs déclarés, et capture des sorties du champ par le crochet du modèle ; sous l'état « slices », crochet de la colonne qui pose les tranches en feuilles."""
        state = leaf_state(state, self.hydro_fields)
        self._hydro_starts = [getattr(state, f) for f in self.hydro_fields]
        if self.with_slices:
            self._slices = SliceLeaves(model.vertical_column)
        model.spatial_leaf_hook = self._hook
        return state

    def _hook(self, sp):
        # Les sorties du champ, empilées (n, P), restent reliées aux poids : le gradient direct passe par elles, B se lit par rapport à elles.
        from meandre.spatial.field_network import SpatialParams
        stacked = sp.to_tensor()
        rebuilt = SpatialParams.from_tensor(stacked)
        for k, v in sp.__dict__.items():
            if k not in rebuilt.__dict__:
                rebuilt.__dict__[k] = v
        self.params = stacked
        return rebuilt

    def end_forward(self, model, end_state) -> None:
        """A_k et B_k par m rétropropagations de l'état de fin de bloc, graphe gardé pour la perte."""
        import time
        model.spatial_leaf_hook = None
        if self._slices is not None:
            self._slices.release()
        if self.params is None:
            raise RuntimeError("gradient propage : les sorties du champ n'ont pas ete capturees pendant le bloc")
        t0 = time.perf_counter()
        starts = self.starts
        ends = [getattr(end_state, f) for f in self.hydro_fields] + (self._slices.ends() if self._slices is not None else [])
        if len(ends) != len(self.fields):
            raise RuntimeError(f"gradient propage : {len(ends)} etats en fin de bloc pour {len(self.fields)} colonnes de la sensibilite")
        # Continuite : l'etat d'entree de ce bloc doit etre l'etat de fin du precedent (tranches comprises).
        if self._previous_end is not None:
            current = [s.detach() for s in self._hydro_starts] + ([self._slices.start_values[:, k] for k in range(self._slices.n_slices)] if self._slices is not None and self._slices.start_values is not None else [])
            if len(current) == len(self._previous_end):
                gap = max(float((a - b).abs().max()) for a, b in zip(current, self._previous_end))
                self.stats["continuity"] = max(self.stats["continuity"], gap)
            else:
                self.stats["continuity"] = float("inf")
        self._previous_end = [e.detach().clone() for e in ends]
        if self.params.requires_grad:
            self.A, self.B, self.passing = node_jacobians(ends, starts, self.params, retain_graph=True, batched=bool(settings.get("trainer.propagated_state_gradient_batched")))
        else:
            n, P = self.params.shape
            self.A = torch.zeros(n, len(self.fields), len(self.fields), dtype=self.params.dtype, device=self.params.device)
            self.B = torch.zeros(n, len(self.fields), P, dtype=self.params.dtype, device=self.params.device)
            self.passing = [True] * len(self.fields)
        if self.J is None:
            self.J = torch.zeros_like(self.B)
        self.stats["seconds_jacobians"] += time.perf_counter() - t0

    def state_gradient(self) -> Tensor:
        """g_k (n, m) : gradient déposé sur les feuilles de l'état d'entrée par la rétropropagation de la perte."""
        return torch.stack([s.grad if s.grad is not None else torch.zeros_like(s) for s in self.starts], dim=1)

    def correction(self, g: Tensor) -> Tensor:
        """J_kᵀ g_k, gradient par rapport aux sorties du champ (n, P)."""
        return torch.einsum("nmp,nm->np", self.J, g.to(self.J.dtype))

    def advance(self) -> None:
        """J_{k+1} = A_k J_k + B_k ; un tronçon dont la sensibilité n'est pas finie repart de zéro. Libère le graphe du bloc."""
        J = torch.einsum("nji,nip->njp", self.A, self.J) + self.B
        bad = ~torch.isfinite(J).all(dim=(1, 2))
        if bool(bad.any()):
            self.stats["non_finite_nodes"] += int(bad.sum())
            J = torch.where(bad[:, None, None], torch.zeros_like(J), J)
        self.J = J.detach()
        self.stats["blocks"] += 1
        self.params = None
        self._hydro_starts = None
        self._slices = None
        self.A = self.B = None

    def detached_params(self) -> Tensor:
        return self.params.detach()
