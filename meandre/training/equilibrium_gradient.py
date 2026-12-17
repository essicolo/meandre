"""Gradient de l'état d'équilibre périodique (`trainer.equilibrium_gradient`), 2026-11-30, registre R690.

Motif. L'entraînement découpe la période en blocs et détache l'état du sol entre deux blocs ; l'état de départ de l'époque est une mise à l'équilibre calculée hors du graphe. Le gradient ignore donc toute dépendance de l'état d'entrée d'un bloc aux paramètres. Sous le profil jusqu'au roc, le stock profond garde la mémoire de plusieurs années : l'optimiseur le vide à chaque époque dans le sens de son effet immédiat et la perte de la série entière se dégrade.

Remède. L'équilibre périodique S* vérifie S* = Φ(S*, p), Φ étant la simulation d'un cycle (l'année rejouée par la mise à l'équilibre) et p les sorties du champ spatial par tronçon. Par le théorème des fonctions implicites, dS*/dp = (I − A)⁻¹ B, avec A = ∂Φ/∂S et B = ∂Φ/∂p. La sensibilité de l'état d'entrée de chaque bloc qui part à la même date que le cycle est approchée par celle de l'équilibre ; pour le gradient g = ∂L_k/∂S_k de la perte du bloc par rapport à son état d'entrée, la contribution aux sorties du champ vaut Bᵀ λ, où λ = (I − Aᵀ)⁻¹ g = Σ_j (Aᵀ)^j g (série de Neumann, tronquée au nombre d'itérations déclaré : une série tronquée à K termes est la sensibilité d'un état parti de K cycles plus tôt d'un départ indépendant des paramètres).

Le sol d'un tronçon ne dépend que de son forçage et de ses propres paramètres : A et B sont des matrices par tronçon (m états par m états, m états par P sorties du champ). Chaque ligne s'obtient pour tous les tronçons à la fois par un seul produit vecteur-jacobienne, si bien que m rétropropagations à travers un cycle suffisent par époque, et que la correction de chaque bloc n'est plus que de l'algèbre par tronçon suivie d'une rétropropagation à travers le seul champ spatial.
"""
from __future__ import annotations

import dataclasses

import torch
from torch import Tensor


def node_jacobians(ends: list[Tensor], starts: list[Tensor], params: Tensor, retain_graph: bool = False, batched: bool = False) -> tuple[Tensor, Tensor, list[bool]]:
    """Jacobiennes par tronçon de l'état de fin de cycle.

    `ends[j]` (n,) est l'état j en fin de cycle, calculé avec graphe depuis les feuilles `starts[i]` (n,) et `params` (n, P). Rend A (n, m, m) avec A[:, j, i] = ∂ends_j/∂starts_i, B (n, m, P) avec B[:, j] = ∂ends_j/∂params, et, par état, s'il ne fait que traverser le cycle (fin identique au départ : stock sans dynamique, dont l'équilibre n'est pas défini) ; un tel état reçoit A et B nuls.
    Hypothèse : aucun état d'un tronçon ne dépend d'un autre tronçon, d'où une seule rétropropagation par état.
    `params` peut être un tenseur intermédiaire du graphe (sorties du champ encore reliées à ses poids). `retain_graph` garde le graphe après la dernière rétropropagation, pour celle de la perte qui suit.
    """
    n, m = params.shape[0], len(starts)
    A = torch.zeros(n, m, m, dtype=params.dtype, device=params.device)
    B = torch.zeros(n, m, params.shape[1], dtype=params.dtype, device=params.device)
    passing = [ends[j] is starts[j] or not ends[j].requires_grad for j in range(m)]
    active = [j for j in range(m) if not passing[j]]
    if batched and len(active) > 1:
        # Une seule retropropagation vectorisee sur les etats (is_grads_batched) : la carte graphique est limitee par le lancement des
        # noyaux, non par le calcul, et m retropropagations successives coutaient 80 % du temps d'un bloc du sol a tranches (2026-12-02).
        k = len(active)
        outs = [ends[j] for j in active]
        grad_outputs = [torch.zeros(k, *ends[j].shape, dtype=ends[j].dtype, device=ends[j].device).index_fill_(0, torch.tensor([c], device=ends[j].device), 1.0) for c, j in enumerate(active)]
        grads = torch.autograd.grad(outs, list(starts) + [params], grad_outputs=grad_outputs, retain_graph=retain_graph, allow_unused=True, is_grads_batched=True)
        for c, j in enumerate(active):
            for i in range(m):
                if grads[i] is not None:
                    A[:, j, i] = grads[i][c].to(A.dtype)
            if grads[m] is not None:
                B[:, j] = grads[m][c].to(B.dtype)
        return A, B, passing
    for count, j in enumerate(active):
        grads = torch.autograd.grad(ends[j].sum(), list(starts) + [params], retain_graph=retain_graph or count < len(active) - 1, allow_unused=True)
        for i in range(m):
            if grads[i] is not None:
                A[:, j, i] = grads[i].to(A.dtype)
        if grads[m] is not None:
            B[:, j] = grads[m].to(B.dtype)
    return A, B, passing


def adjoint(A: Tensor, g: Tensor, iterations: int, tolerance: float) -> tuple[Tensor, int, bool]:
    """λ = Σ_j (Aᵀ)^j g par tronçon, A (n, m, m), g (n, m) ; arrêt quand le terme ajouté, rapporté à λ, passe sous la tolérance sur tous les tronçons, ou après `iterations` termes. Rend λ, le nombre de termes et la convergence."""
    lam = g.clone()
    term = g.clone()
    scale = g.abs().amax(dim=1).clamp(min=torch.finfo(g.dtype).tiny)
    for k in range(1, iterations + 1):
        term = torch.einsum("nji,nj->ni", A, term)
        lam = lam + term
        if bool(((term.abs().amax(dim=1) / torch.maximum(scale, lam.abs().amax(dim=1))) < tolerance).all()):
            return lam, k, True
    return lam, iterations, False


def equilibrium_sensitivity(A: Tensor, B: Tensor, iterations: int, tolerance: float) -> tuple[Tensor, int, bool]:
    """dS*/dp = (I − A)⁻¹ B = Σ_j A^j B par tronçon, A (n, m, m), B (n, m, P), série de Neumann arrêtée comme `adjoint` ; rend la sensibilité (n, m, P), le nombre de termes et la convergence."""
    sens = B.clone()
    term = B.clone()
    scale = B.abs().amax(dim=(1, 2)).clamp(min=torch.finfo(B.dtype).tiny)
    for k in range(1, iterations + 1):
        term = torch.einsum("nji,nip->njp", A, term)
        sens = sens + term
        if bool(((term.abs().amax(dim=(1, 2)) / torch.maximum(scale, sens.abs().amax(dim=(1, 2)))) < tolerance).all()):
            return sens, k, True
    return sens, iterations, False


def field_gradient(B: Tensor, lam: Tensor) -> Tensor:
    """Gradient par rapport aux sorties du champ, (n, P) : Bᵀ λ par tronçon."""
    return torch.einsum("njp,nj->np", B, lam)


def leaf_state(state, fields: list[str]):
    """Copie de l'état où les champs déclarés sont des feuilles qui demandent un gradient."""
    return dataclasses.replace(state, **{f: getattr(state, f).detach().clone().requires_grad_(True) for f in fields})


SLICES = "slices"


class SliceLeaves:
    """Teneurs des tranches profondes (column.deep_slices) en feuilles, pour la sensibilité de l'état : l'état « slices » ne vit pas dans HydroState mais dans l'état interne de la colonne (`HydrotelColumn._aux.slices`, (n, N)), détaché par `setup_simulate` d'un appel au suivant. Le crochet posé sur la colonne remplace, en fin de `setup_simulate`, ces teneurs par N feuilles (n,), une par tranche ; `ends` lit les teneurs de fin. Avant le premier pas d'une simulation sans état repris, les tranches n'existent pas encore (elles se déduisent de theta2 et theta3) : les feuilles sont alors nulles et non lues, A et B de leurs colonnes nuls au départ."""

    def __init__(self, column):
        if not getattr(column, "deep_slices", 0):
            raise ValueError("etat « slices » demande au gradient de l'etat sans sol a tranches (column.deep_slices = 0)")
        self.column = column
        self.n_slices = int(column.deep_slices)
        self.leaves: list[Tensor] | None = None
        self.start_values: Tensor | None = None
        column.slices_start_hook = self._hook

    def _hook(self, aux) -> None:
        n, dev, dt = aux.theta1.shape[0], aux.theta1.device, aux.theta1.dtype
        if aux.slices is not None and aux.slices.shape == (n, self.n_slices):
            self.start_values = aux.slices.detach()
            self.leaves = [aux.slices[:, k].detach().clone().requires_grad_(True) for k in range(self.n_slices)]
            aux.slices = torch.stack(self.leaves, dim=1)
        else:
            self.start_values = None
            self.leaves = [torch.zeros(n, device=dev, dtype=dt, requires_grad=True) for _ in range(self.n_slices)]

    def release(self) -> None:
        self.column.slices_start_hook = None

    def starts(self) -> list[Tensor]:
        if self.leaves is None:
            raise RuntimeError("gradient de l'etat : le crochet des tranches n'a pas ete appele (setup_simulate de la colonne d'Hydrotel)")
        return list(self.leaves)

    def ends(self) -> list[Tensor]:
        end = getattr(self.column, "_aux", None)
        end = getattr(end, "slices", None)
        if end is None:
            raise RuntimeError("gradient de l'etat : aucune tranche en fin de simulation")
        return [end[:, k] for k in range(self.n_slices)]


def split_fields(fields: list[str]) -> tuple[list[str], bool]:
    """États de HydroState, et présence de l'état des tranches (« slices »)."""
    return [f for f in fields if f != SLICES], SLICES in fields


def expanded_names(fields: list[str], n_slices: int) -> list[str]:
    """Noms des m colonnes de la sensibilité : états de HydroState, puis une colonne par tranche."""
    hydro, slices = split_fields(fields)
    return hydro + ([f"{SLICES}[{k}]" for k in range(n_slices)] if slices else [])


def state_gradient(state, fields: list[str]) -> Tensor:
    """Gradient accumulé sur les feuilles de l'état, (n, m) ; zéro pour une feuille que la perte ne lit pas."""
    return torch.stack([getattr(state, f).grad if getattr(state, f).grad is not None else torch.zeros_like(getattr(state, f)) for f in fields], dim=1)


class EquilibriumJacobians:
    """Jacobiennes A et B du cycle de mise à l'équilibre d'un HydroModel, à l'état d'équilibre et aux paramètres courants."""

    def __init__(self, model, point: dict, fields: list[str], autocast=None):
        from meandre.spatial.field_network import SpatialParams
        from meandre.training.selection_years import _onload

        hydro, with_slices = split_fields(list(fields))
        self.first_day_of_year = int(point["cycle"]["day_of_year"][0])
        current = model._snapshot_attributes()
        model._restore_attributes([(m, {k: _onload(v) for k, v in d.items()}) for m, d in point["attributes"]])
        captured = {}

        def hook(sp):
            # Les sorties du champ deviennent une feuille (n, P) : B se lit par rapport à elle.
            leaf = sp.to_tensor().detach().requires_grad_(True)
            rebuilt = SpatialParams.from_tensor(leaf)
            for k, v in sp.__dict__.items():
                if k not in rebuilt.__dict__:
                    rebuilt.__dict__[k] = v
            captured["params"] = leaf
            return rebuilt

        model.spatial_leaf_hook = hook
        slices = None
        try:
            # Etat des tranches (« slices ») : feuilles posees par le crochet de la colonne, l'etat du point d'equilibre portant ses tranches.
            slices = SliceLeaves(model.vertical_column) if with_slices else None
            self.fields = expanded_names(list(fields), slices.n_slices if slices is not None else 0)
            start = leaf_state(point["state"], hydro)
            starts = [getattr(start, f) for f in hydro]
            with torch.enable_grad(), (autocast if autocast is not None else _null()):
                _, end = model.simulate(initial_state=start, continue_state=True, tbptt_steps=0, **point["cycle"])[:2]
            ends = [getattr(end, f) for f in hydro]
            if slices is not None:
                starts, ends = starts + slices.starts(), ends + slices.ends()
            self.A, self.B, self.passing = node_jacobians(ends, starts, captured["params"])
        finally:
            model.spatial_leaf_hook = None
            if slices is not None:
                slices.release()
            model._restore_attributes(current)

    def correction(self, g: Tensor, iterations: int, tolerance: float) -> tuple[Tensor, int, bool]:
        """Gradient par rapport aux sorties du champ, (n, P), pour le gradient g (n, m) de la perte d'un bloc par rapport à son état d'entrée."""
        lam, k, converged = adjoint(self.A, g.to(self.A.dtype), iterations, tolerance)
        return field_gradient(self.B, lam), k, converged

    def spectral_radius(self) -> Tensor:
        """Rayon spectral de A par tronçon : la part de l'état qui survit à un cycle."""
        return torch.linalg.eigvals(self.A).abs().amax(dim=1)


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def push_field_gradient(model, node_coords: Tensor, territorial, d: Tensor) -> None:
    """Rétropropage le gradient d (n, P) des sorties du champ jusqu'à ses poids, sans toucher à la simulation : une passe du seul champ spatial."""
    sp = model.spatial_encoder(node_coords, territorial.to_tensor()).to_tensor()
    (sp * d.to(sp.dtype)).sum().backward()
