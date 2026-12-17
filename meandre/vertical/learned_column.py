"""Colonne à lois apprises : trois stocks d'eau qui conservent la masse, dont les lois de vidange sont des réseaux.

Par tronçon, plusieurs colonnes en parallèle (distribution de capacités) portent chacune trois stocks en mm : zone racinaire, versant, nappe. L'apport au sol du jour (pluie et fonte, sorti de la neige clonée) se partage entre ruissellement rapide et infiltration ; la zone racinaire perd l'évapotranspiration réelle et percole vers le versant ; le versant se vide en écoulement hypodermique vers le tronçon et en recharge vers la nappe ; la nappe perd le prélèvement souterrain imposé et le débit de base.

Chaque loi est une FRACTION du stock dont l'eau sort, comprise entre 0 et 1, appliquée explicitement au pas journalier : aucun stock ne devient négatif, le bilan ferme par construction et le schéma ne peut pas diverger. Une fraction de vidange s'écrit sigmoïde(g + h(s)), où s est le stock rapporté à la capacité de sa colonne, h une somme de sigmoïdes à poids et pentes positifs, donc croissante en s, et g, ainsi que les poids, pentes et seuils de h, sortent d'un petit réseau qui lit le vecteur du tronçon et le forçage du jour. Le réseau ne lit pas l'état : ses sorties se calculent pour toute la période en une fois, et la boucle temporelle ne porte que des opérations élément par élément.

L'évapotranspiration réelle vaut l'ETP fois une fraction croissante du stock racinaire, bornée par l'eau disponible, donc jamais au-dessus de l'ETP. Le prélèvement souterrain se prend dans la nappe tant qu'elle a de l'eau ; ce qui n'a pu être pris est rendu par la sortie `pumping_taken`.

Les stocks sont tenus en mm rapportés à la surface du TRONÇON (colonne k : poids w_k fois son stock propre), si bien que leur somme sur les colonnes est le stock du tronçon et que le bilan se lit sans connaître les poids.
"""
from dataclasses import dataclass

import torch
from torch import nn

GATES = ("runoff", "et", "root", "hillslope", "groundwater")
# Stock dont chaque porte lit le remplissage : 0 zone racinaire, 1 versant, 2 nappe.
GATE_STORE = {"runoff": 0, "et": 0, "root": 0, "hillslope": 1, "groundwater": 2}


@dataclass(frozen=True)
class LearnedColumnConfig:
    n_columns: int
    latent_dim: int
    hidden: int
    n_monotone: int
    capacity_mm: tuple
    forcing_scale_mm: float
    temperature_scale_c: float


@dataclass
class LearnedColumnState:
    storage: torch.Tensor  # (n_nodes, n_columns, 3), mm rapportés au tronçon


class LearnedColumn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        k, j = config.n_columns, config.n_monotone
        self.gate_width = 1 + 3 * j
        n_out = len(GATES) * self.gate_width + 1
        self.laws = nn.Sequential(nn.Linear(config.latent_dim + 3, config.hidden), nn.SiLU(), nn.Linear(config.hidden, config.hidden), nn.SiLU(), nn.Linear(config.hidden, n_out))
        self.column_weight_head = nn.Linear(config.latent_dim, k)
        self.capacity_head = nn.Linear(config.latent_dim, k * 3)
        self.capacity_spread = nn.Parameter(torch.linspace(-1.0, 1.0, k)[:, None].repeat(1, 3))
        self.register_buffer("log_capacity_ref", torch.log(torch.tensor(config.capacity_mm, dtype=torch.float32)))

    def initial_state(self, n_nodes, dtype=torch.float32, device=None):
        return LearnedColumnState(torch.zeros(n_nodes, self.config.n_columns, 3, dtype=dtype, device=device))

    @staticmethod
    def total_storage(state):
        return state.storage.sum(dim=(1, 2))

    def column_weights(self, latent):
        return torch.softmax(self.column_weight_head(latent), dim=-1)

    def capacities(self, latent):
        k = self.config.n_columns
        log_c = self.log_capacity_ref.to(latent.dtype) + self.capacity_spread.to(latent.dtype) + self.capacity_head(latent).view(-1, k, 3)
        return torch.exp(log_c)

    def _law_outputs(self, latent, apport, etp, temp):
        cfg = self.config
        t, n = apport.shape
        forcing = torch.stack([apport / cfg.forcing_scale_mm, etp / cfg.forcing_scale_mm, temp / cfg.temperature_scale_c], dim=-1)
        x = torch.cat([latent[None].expand(t, n, -1), forcing], dim=-1)
        return self.laws(x)

    def _gate(self, raw, gate):
        j = self.config.n_monotone
        i = GATES.index(gate) * self.gate_width
        g = raw[..., i]
        a = nn.functional.softplus(raw[..., i + 1:i + 1 + j])
        b = nn.functional.softplus(raw[..., i + 1 + j:i + 1 + 2 * j])
        c = raw[..., i + 1 + 2 * j:i + 1 + 3 * j]
        return g, a, b, c

    @staticmethod
    def _fraction(g, a, b, c, s):
        # g, s : (..., ) ; a, b, c : (..., J). Croissante en s puisque a, b >= 0.
        return torch.sigmoid(g + (a * torch.sigmoid(b * (s[..., None] - c))).sum(-1))

    def drain_fraction_curve(self, gate, latent, s, etp, temp, apport):
        """Fraction de vidange d'une porte en fonction du remplissage s, pour un tronçon et un forçage fixés (lecture des lois apprises)."""
        dt = latent.dtype
        raw = self._law_outputs(latent[None], torch.tensor([[apport]], dtype=dt), torch.tensor([[etp]], dtype=dt), torch.tensor([[temp]], dtype=dt))[0, 0]
        g, a, b, c = self._gate(raw, gate)
        return self._fraction(g.expand_as(s), a.expand(s.shape[0], -1), b.expand(s.shape[0], -1), c.expand(s.shape[0], -1), s)

    def run(self, state, apport, etp, temp, latent, pumping, keep_states=False):
        """Simule les jours de `apport` (jours, tronçons), en mm/j. Rend les flux du tronçon en mm/j et l'état final.

        Les cinq fractions du jour se lisent sur les stocks du DÉBUT du jour (schéma explicite), puis s'appliquent dans l'ordre aux quantités restantes : le bilan ferme quel que soit l'ordre, et les fractions se calculent en une seule opération groupée.
        """
        j = self.config.n_monotone
        raw = self._law_outputs(latent, apport, etp, temp)  # (T, N, n_out)
        weights = self.column_weights(latent)  # (N, K)
        cap = self.capacities(latent) * weights[..., None]  # capacité rapportée au tronçon, (N, K, 3)
        gate_cap = cap[..., [GATE_STORE[g] for g in GATES]]  # (N, K, 5)
        n_gates = len(GATES)
        body = raw[..., :-1].reshape(*raw.shape[:2], n_gates, self.gate_width)
        g = body[..., 0][:, :, None, :]  # (T, N, 1, 5)
        a = nn.functional.softplus(body[..., 1:1 + j])[:, :, None]  # (T, N, 1, 5, J)
        b = nn.functional.softplus(body[..., 1 + j:1 + 2 * j])[:, :, None]
        c = body[..., 1 + 2 * j:1 + 3 * j][:, :, None]
        split = torch.sigmoid(raw[..., -1])[:, :, None]  # part hypodermique de la vidange du versant, (T, N, 1)
        inflow_all = apport[..., None] * weights  # (T, N, K)
        demand_all = etp[..., None] * weights
        pump_all = pumping[..., None] * weights
        days = zip(g.unbind(0), a.unbind(0), b.unbind(0), c.unbind(0), split.unbind(0), inflow_all.unbind(0), demand_all.unbind(0), pump_all.unbind(0))
        s1, s2, s3 = state.storage.unbind(-1)
        names = ("q_fast", "q_interflow", "q_base", "etr", "recharge", "pumping_taken")
        series = {k: [] for k in names}
        stores = []
        for g_d, a_d, b_d, c_d, split_d, inflow, demand, pump in days:
            fill = torch.stack([s1, s1, s1, s2, s3], dim=-1) / gate_cap  # (N, K, 5)
            f = torch.sigmoid(g_d + (a_d * torch.sigmoid(b_d * (fill[..., None] - c_d))).sum(-1))
            f_runoff, f_et, f_root, f_hill, f_gw = f.unbind(-1)
            q_fast = f_runoff * inflow
            s1 = s1 + inflow - q_fast
            etr = torch.minimum(demand * f_et, s1)
            s1 = s1 - etr
            perc = f_root * s1
            s1 = s1 - perc
            drain = f_hill * s2
            interflow = split_d * drain
            recharge = drain - interflow
            s2 = s2 + perc - drain
            s3 = s3 + recharge
            taken = torch.minimum(pump, s3)
            s3 = s3 - taken
            base = f_gw * s3
            s3 = s3 - base
            for k, v in zip(names, (q_fast, interflow, base, etr, recharge, taken)):
                series[k].append(v)
            if keep_states:
                stores.append(torch.stack([s1, s2, s3], dim=-1).sum(1))
        out = {k: torch.stack(v).sum(-1) for k, v in series.items()}
        if keep_states:
            out["storage"] = torch.stack(stores)
        return out, LearnedColumnState(torch.stack([s1, s2, s3], dim=-1))
