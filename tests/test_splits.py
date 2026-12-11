import pandas as pd
import pytest

from data.queries import STATCAST_GLOB
from tools.splits import compute_platoon_splits, get_platoon_splits

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")
ALCANTARA = 645261
JUDGE = 592450


def test_stat_formulas_on_hand_made_data():
    # Eight right-handed PAs: single, HR, walk, HBP, strikeout, sac fly, out, truncated.
    events = ["single", "home_run", "walk", "hit_by_pitch", "strikeout", "sac_fly", "field_out",
              "truncated_pa"]
    pitches = pd.DataFrame({
        "events": events + [None],
        "stand": ["R"] * 9,
        "woba_value": [0.9, 2.0, 0.7, 0.7, 0, 0, 0, 0, None],
        "woba_denom": [1, 1, 1, 1, 1, 1, 1, 0, None],
    })
    right = compute_platoon_splits(pitches, player_id=1, role="pitcher").vs_right
    assert right.plate_appearances == 7          # truncated_pa and the non-final pitch don't count
    assert right.at_bats == 4                    # single, HR, strikeout, out
    assert (right.hits, right.home_runs, right.walks, right.strikeouts) == (2, 1, 1, 1)
    assert right.avg == 0.5                      # 2 hits / 4 AB
    assert right.obp == round(4 / 7, 3)          # (2 H + 1 BB + 1 HBP) / (4 AB + 1 BB + 1 HBP + 1 SF)
    assert right.slg == 1.25                     # (1 + 4 total bases) / 4 AB
    assert right.woba == round(4.3 / 7, 3)
    assert right.k_pct == round(100 / 7, 1)


def test_no_plate_appearances_gives_none_not_crash():
    pitches = pd.DataFrame({"events": [None], "stand": ["L"], "woba_value": [None], "woba_denom": [None]})
    right = compute_platoon_splits(pitches, player_id=1, role="pitcher").vs_right
    assert right.plate_appearances == 0
    assert right.avg is None and right.woba is None


def _line(split):
    return (split.plate_appearances, split.at_bats, split.hits, split.home_runs, split.walks,
            split.strikeouts, split.hit_by_pitch, split.avg, split.obp, split.slg)


# Official 2026 lines from the MLB Stats API (statSplits, sitCodes vl/vr).
@needs_cache
@pytest.mark.parametrize("player_id, role, left, right", [
    (ALCANTARA, "pitcher",
     (534, 484, 124, 18, 44, 90, 3, 0.256, 0.321, 0.432),
     (360, 337, 80, 6, 15, 63, 6, 0.237, 0.281, 0.326)),
    (JUDGE, "batter",
     (81, 62, 15, 6, 18, 22, 0, 0.242, 0.407, 0.548),
     (204, 175, 42, 12, 25, 63, 2, 0.240, 0.342, 0.497)),
])
def test_matches_official_split_lines(player_id, role, left, right):
    splits = get_platoon_splits(player_id, 2026, role)
    assert _line(splits.vs_left) == left
    assert _line(splits.vs_right) == right
