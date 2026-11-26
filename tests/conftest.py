"""Garde-fous communs à toute la suite.

Trois modules (nappe apprise, phénologie par classe, nappe libre) posent la double précision par
torch.set_default_dtype sans la rendre, et huit tests du routage par opérateur et de l'encodeur
de contexte échouaient alors pour un simple mélange Float/Double, uniquement quand la suite
tournait en entier (mesuré 2026-10-07). Le dtype par défaut est rendu après chaque test.
"""
import pytest
import torch


@pytest.fixture(autouse=True)
def _default_dtype_returned():
    old = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(old)


@pytest.fixture(autouse=True)
def _settings_returned():
    """`settings.configure` fige chaque réglage, y compris à son défaut : une variable d'environnement posée ensuite par un autre banc n'était plus lue (bancs du milieu humide en échec après `test_settings_pilot_sections.py`, 2026-11-26). Les réglages résolus sont oubliés après chaque test."""
    from meandre.utils import settings
    try:
        yield
    finally:
        settings._configured.clear()
