"""Garde des blocs aberrants (`trainer.block_norm_skip_ratio`, R690, 2026-11-29) : normes par bloc de l'epoque du Saint-Laurent sud-ouest mesurees par la sonde des conflits (mediane 0,0116, blocs ordinaires jusqu'a 0,152, blocs aberrants 1,38, 3,24 et 18,8)."""
from meandre.training.trainer import block_is_aberrant
from meandre.utils import settings


def test_default_is_off():
    assert settings.get("trainer.block_norm_skip_ratio") == 0.0
    assert not block_is_aberrant(1e14, [0.01, 0.02], 0.0)


def test_skips_only_the_aberrant_blocks():
    history = [0.0116] * 50 + [0.152, 0.151, 0.0973]
    assert not any(block_is_aberrant(x, history, 50.0) for x in (0.152, 0.5))
    assert all(block_is_aberrant(x, history, 50.0) for x in (1.38, 3.24, 18.8))
    assert not block_is_aberrant(18.8, [], 50.0)
