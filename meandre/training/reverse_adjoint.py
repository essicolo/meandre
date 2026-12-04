"""Gradient entre blocs par parcours à rebours (`trainer.reverse_adjoint`, 2026-12-03).

Motif. L'état du sol passe d'un bloc au suivant, et le gradient d'un bloc doit savoir ce que son état final change aux blocs d'après. La sensibilité propagée (propagated_gradient.py) le calcule vers l'avant, au prix d'une rétropropagation par état du sol et par bloc : dix sous le sol à six tranches, 80 % du temps d'un bloc.

Remède. Les blocs se parcourent du dernier au premier. Le bloc k part de l'état enregistré par une passe sans gradient ; sa perte reçoit en plus λ_{k+1} · S_fin, où λ_{k+1} est le gradient de la perte des blocs suivants par rapport à leur état d'entrée. Une seule rétropropagation donne le gradient des paramètres et λ_k, celui de l'état d'entrée du bloc k. À poids figés, la somme des blocs est le gradient exact de la série pour les états déclarés ; à l'entraînement, les états enregistrés ont au plus une époque de retard sur les poids.
"""
from __future__ import annotations

import torch
from torch import Tensor

from meandre.training.equilibrium_gradient import SliceLeaves, leaf_state, split_fields
from meandre.utils import settings


class ReverseAdjoint:
    """λ (n, m) du bloc traité au bloc précédent, dans l'ordre des états déclarés puis des tranches."""

    def __init__(self, fields: list[str]):
        self.hydro_fields, self.with_slices = split_fields(list(fields))
        self.adjoint: list[Tensor] | None = None
        self._starts: list[Tensor] | None = None
        self._slices: SliceLeaves | None = None
        self.non_finite = 0
        self.outliers = 0
        self.last = ""  # plus fort effet transmis par le dernier bloc, lu par trainer.block_timing

    def begin_block(self, model, state):
        """État d'entrée du bloc en feuilles ; les tranches le deviennent par le crochet de la colonne."""
        state = leaf_state(state, self.hydro_fields)
        self._starts = [getattr(state, f) for f in self.hydro_fields]
        self._slices = SliceLeaves(model.vertical_column) if self.with_slices else None
        return state

    def future_loss(self, end_state) -> Tensor | float:
        """λ · S_fin : effet de l'état final de ce bloc sur la perte des blocs suivants, à ajouter à la perte du bloc avant sa rétropropagation."""
        ends = [getattr(end_state, f) for f in self.hydro_fields]
        if self._slices is not None:
            ends += self._slices.ends()
            self._slices.release()
        if self.adjoint is None:
            return 0.0
        return sum((a * e.to(a.dtype)).sum() for a, e in zip(self.adjoint, ends) if e.requires_grad)

    def collect(self) -> None:
        """Après la rétropropagation : le gradient déposé sur l'état d'entrée devient λ du bloc précédent ; un tronçon non fini repart de zéro."""
        starts = self._starts + (self._slices.starts() if self._slices is not None else [])
        g = [s.grad if s.grad is not None else torch.zeros_like(s) for s in starts]
        bad = ~torch.stack([torch.isfinite(x) for x in g]).all(0)
        # Effet aberrant de quelques troncons (1e7 a 1e9 fois la mediane, cinq en 72 blocs au Saint-Laurent sud-ouest, 2026-12-03, cause ouverte) : il empoisonnerait les blocs anterieurs.
        ratio = float(settings.get("trainer.reverse_adjoint_outlier_ratio") or 0.0)
        if ratio > 0.0:
            size = torch.stack([torch.nan_to_num(x.abs(), nan=0.0, posinf=0.0) for x in g]).amax(0)
            reference = torch.quantile(size.float(), 0.99)
            outlier = ~bad & (size > ratio * reference) if float(reference) > 0.0 else torch.zeros_like(bad)
            self.outliers += int(outlier.sum())
            bad = bad | outlier
        self.non_finite += int(bad.sum())
        self.adjoint = [torch.where(bad, torch.zeros_like(x), x).detach() for x in g]
        self._starts = self._slices = None
        a = torch.stack([x.abs() for x in self.adjoint])  # (m, n)
        node = int(a.amax(0).argmax())
        q = torch.quantile(a.amax(0).float(), torch.tensor([0.5, 0.99], device=a.device))
        self.last = f"effet transmis : mediane {float(q[0]):.2g}, 99e centile {float(q[1]):.2g}, maximum {float(a.max()):.2g} (troncon {node}, etat {int(a[:, node].argmax())}) ; {int((a.amax(0) > 1e3 * q[0]).sum())} troncons au-dela de mille fois la mediane"
