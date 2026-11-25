"""Trace du gradient le long de la colonne d'un tronçon (`probe.gradient_trace`, « indice:fichier.npz »), écrite le 2026-11-25.

Motif (R663). La sonde de l'énergie de fonte a placé 95 % du gradient d'une époque provinciale sur un seul tronçon de tête gaspésien, autour du 4 décembre 2016. Pour trouver le processus qui l'amplifie, on cumule, par jour de l'année, le gradient de la perte par rapport à chaque grandeur intermédiaire de la colonne de ce tronçon ; le saut de plusieurs ordres de grandeur entre deux grandeurs voisines désigne le processus. Les valeurs de ces grandeurs sont gardées pour chaque jour de la première passe (les segments recalculés pendant la rétropropagation sont écartés), numérotés depuis le premier jour avec gradient.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


class GradientTrace:
    def __init__(self, spec: str) -> None:
        node, path = spec.split(":", 1)
        self.node = int(node)
        self.path = path
        self.grad_abs: dict[str, np.ndarray] = {}
        self.grad_signed: dict[str, np.ndarray] = {}
        self.values: dict[str, list] = {}
        self.day_index: list[int] = []
        self.day_doy: list[int] = []
        self._cur_doy = None
        self._count = -1
        self._calls = 0

    def observe(self, doy: Tensor, quantities: dict[str, Tensor]) -> None:
        """À chaque pas de la colonne : gradient accroché à chaque grandeur, valeurs gardées à la première passe."""
        if not torch.is_grad_enabled():
            return
        d = int(doy.reshape(-1)[0])
        first_pass = self._cur_doy is None or d == self._cur_doy % 366 + 1 or (self._cur_doy >= 365 and d == 1)
        if first_pass:
            self._cur_doy = d
            self._count += 1
            self.day_index.append(self._count)
            self.day_doy.append(d)
        for name, t in quantities.items():
            if t is None or not torch.is_tensor(t):
                continue
            v = t.reshape(-1)[self.node] if t.numel() > self.node else t.reshape(-1)[0]
            if first_pass:
                self.values.setdefault(name, []).append(float(v.detach()))
            if t.requires_grad:
                t.register_hook(self._hook(name, d))

    def _hook(self, name: str, d: int):
        def f(g: Tensor) -> None:
            if g is None:
                return
            v =float(g.reshape(-1)[self.node]) if g.numel() > self.node else float(g.reshape(-1)[0])
            self.grad_abs.setdefault(name, np.zeros(367))[d] += abs(v)
            self.grad_signed.setdefault(name, np.zeros(367))[d] += v
            self._calls += 1
            if self._calls % 5000 == 0:
                self.save()
        return f

    def save(self) -> None:
        out = {"node": self.node, "day_index": np.array(self.day_index), "day_doy": np.array(self.day_doy)}
        for k, v in self.grad_abs.items():
            out[f"gabs_{k}"] = v
            out[f"gsig_{k}"] = self.grad_signed[k]
        n = len(self.day_index)
        for k, v in self.values.items():
            if len(v) == n:
                out[f"val_{k}"] = np.array(v)
        np.savez(self.path, **out)
