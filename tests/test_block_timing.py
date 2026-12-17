"""Réglages du test de coût : chronométrage des blocs et arrêt après quelques blocs (2026-12-02)."""
from meandre.utils import settings


def test_cost_test_settings_declared_and_off_by_default():
    assert settings.SCHEMA["trainer.block_timing"].default is False
    assert settings.SCHEMA["trainer.max_blocks"].default == 0
