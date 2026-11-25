"""Stations retirées de l'entraînement et de la validation (`training.held_out_stations`, 2026-11-25)."""
import os


def held_out_indices(spec, station_ids):
    """Indices, dans l'ordre du domaine, des stations nommées par `spec` : un fichier d'un identifiant par ligne, ou une liste séparée par des virgules. Une station absente du domaine arrête tout."""
    ids = open(spec, encoding="utf-8").read().split() if os.path.isfile(spec) else spec.split(",")
    ids = [x.strip() for x in ids if x.strip()]
    known = list(station_ids)
    missing = [x for x in ids if x not in known]
    if missing:
        raise ValueError(f"training.held_out_stations : stations absentes du domaine {missing}")
    return sorted(known.index(x) for x in ids)
