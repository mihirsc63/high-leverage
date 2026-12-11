import pandas as pd
import pytest

from data.queries import STATCAST_GLOB
from tools.zones import compute_zone_tendencies, get_zone_tendencies

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")
ALCANTARA = 645261
JUDGE = 592450


def _pitches(rows):
    return pd.DataFrame(rows, columns=["pitch_type", "zone", "description", "events",
                                       "woba_value", "woba_denom"])


def test_rates_on_hand_made_data():
    pitches = _pitches([
        ("FF", 5, "swinging_strike", None, None, None),     # in zone, whiff
        ("FF", 5, "hit_into_play", "single", 0.9, 1),       # in zone, contact, single
        ("FF", 1, "called_strike", None, None, None),       # in zone, no swing
        ("FF", 14, "foul_tip", None, None, None),           # chase, whiff (foul tips count)
        ("FF", 14, "ball", None, None, None),               # outside, taken
        ("SL", 13, "ball", "walk", 0.7, 1),                 # outside, taken, walk
    ])
    result = compute_zone_tendencies(pitches, player_id=1, role="pitcher")
    fastball = result.by_pitch_type[0]
    assert (fastball.pitch_type, fastball.pitches) == ("FF", 5)
    assert fastball.zone_pct == 60.0      # 3 of 5 in zones 1-9
    assert fastball.swing_pct == 60.0     # 3 swings of 5 pitches
    assert fastball.whiff_pct == 66.7     # 2 whiffs of 3 swings
    assert fastball.chase_pct == 50.0     # 1 swing of 2 pitches outside
    middle = next(cell for cell in fastball.zones if cell.zone == 5)
    assert (middle.pitches, middle.swing_pct, middle.whiff_pct, middle.woba) == (2, 100.0, 50.0, 0.9)
    assert result.overall.pitches == 6 and result.overall.chase_pct == pytest.approx(33.3)


def test_untracked_pitches_are_skipped():
    pitches = _pitches([("FF", 5, "ball", None, None, None), (None, None, "ball", None, None, None)])
    assert compute_zone_tendencies(pitches, player_id=1, role="pitcher").overall.pitches == 1


# Savant's published 2026 whiff % for Alcantara (pitch arsenal stats).
@needs_cache
def test_alcantara_whiff_pct_matches_savant():
    result = get_zone_tendencies(ALCANTARA, 2026, "pitcher")
    whiffs = {profile.pitch_type: profile.whiff_pct for profile in result.by_pitch_type}
    assert whiffs == {"SI": 12.0, "CH": 28.2, "FF": 20.8, "FC": 24.1, "ST": 23.1, "SL": 25.9, "CU": 17.5}


@needs_cache
@pytest.mark.parametrize("player_id, role", [(ALCANTARA, "pitcher"), (JUDGE, "batter")])
def test_zone_cells_add_up(player_id, role):
    overall = get_zone_tendencies(player_id, 2026, role).overall
    assert sum(cell.pitches for cell in overall.zones) == overall.pitches
    assert sum(cell.pct_of_pitches for cell in overall.zones) == pytest.approx(100, abs=0.5)
