"""Liste explicite des stations retirées (`training.held_out_stations`)."""
import pytest

from meandre.run.held_out import held_out_indices
from meandre.utils import settings


def test_default_is_off():
    assert settings.get("training.held_out_stations") is None


def test_list_and_file_give_domain_indices(tmp_path):
    ids = ["abit:080707", "gasp:022513", "mont:030101"]
    assert held_out_indices("mont:030101, abit:080707", ids) == [0, 2]
    f = tmp_path / "pli.txt"
    f.write_text("gasp:022513\nabit:080707\n", encoding="utf-8")
    assert held_out_indices(str(f), ids) == [0, 1]
    with pytest.raises(ValueError):
        held_out_indices("outv:000000", ids)
