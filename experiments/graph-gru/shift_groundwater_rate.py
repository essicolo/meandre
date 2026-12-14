"""Point de reprise dont la vitesse commune de vidange de la nappe (`cell.log_groundwater_rate`) est multipliée par un facteur, tous les autres poids inchangés : départ d'un affinage dans un autre creux de la perte que celui où l'entraînement s'est arrêté.

Recette : section `[shift]`, clés `checkpoint` (point de reprise d'origine), `factor` (multiplicateur de la vitesse), `out` (point de reprise écrit).

    python experiments/graph-gru/shift_groundwater_rate.py recette.toml
"""
import math
import sys
import tomllib
from pathlib import Path

import torch


def main():
    rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["shift"]
    state = torch.load(rc["checkpoint"], map_location="cpu")
    before = float(state["cell.log_groundwater_rate"])
    state["cell.log_groundwater_rate"] = state["cell.log_groundwater_rate"] + math.log(rc["factor"])
    Path(rc["out"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, rc["out"])
    print(f"vitesse commune (logarithme) : {before:.3f} -> {float(state['cell.log_groundwater_rate']):.3f}, facteur {rc['factor']:g} ; écrit {rc['out']}")


if __name__ == "__main__":
    main()
