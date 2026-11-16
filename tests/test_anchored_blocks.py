"""Blocs calés sur l'année hydrologique : un été entier par bloc annuel, aucun bloc plus long que demandé."""
import pandas as pd
import torch

from meandre.training.trainer import anchored_block_ends

DATES = pd.date_range("2001-01-01", "2021-12-31")
DOY = torch.tensor(DATES.dayofyear.to_numpy())


def _blocks(chunk, jitter=0, offset=100):
    ends = anchored_block_ends(DOY, offset, chunk, 274, jitter)
    starts = [offset] + ends[:-1]
    return [(a - offset, b - offset) for a, b in zip(starts, ends)]


def test_blocks_cover_the_period_without_exceeding_the_length():
    for chunk in (90, 180, 365):
        blocks = _blocks(chunk, jitter=17)
        assert blocks[0][0] == 0 and blocks[-1][1] == len(DATES)
        assert all(b0[1] == b1[0] for b0, b1 in zip(blocks[:-1], blocks[1:]))
        assert max(b - a for a, b in blocks) <= chunk + 1


def test_yearly_blocks_hold_a_whole_summer():
    for jitter in (0, 30, 59):
        for a, b in _blocks(365, jitter):
            summers = set(DATES[a:b][DATES[a:b].month.isin([6, 7, 8, 9])].year)
            for year in summers:
                whole = (DATES.year == year) & DATES.month.isin([6, 7, 8, 9])
                assert whole[a:b].sum() == whole.sum()
