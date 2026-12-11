import pandas as pd
import pytest

from data.queries import STATCAST_GLOB
from tools.matchup import compute_matchup, get_matchup_history

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")


def test_log_and_counts_on_hand_made_data():
    pitches = pd.DataFrame({
        "game_date": pd.to_datetime(["2026-05-01"] * 3 + ["2026-06-10"] * 2),
        "game_year": [2026] * 5,
        "game_pk": [1, 1, 1, 2, 2],
        "at_bat_number": [10, 10, 10, 4, 4],
        "inning": [3, 3, 3, 1, 1],
        "pitch_type": ["SI", "SI", "CH", "CH", "SI"],
        "events": [None, None, "strikeout", None, "home_run"],
        "woba_value": [None, None, 0.0, None, 2.0],
        "woba_denom": [None, None, 1, None, 1],
    })
    history = compute_matchup(pitches, pitcher_id=1, batter_id=2)
    assert history.seasons == [2026]
    assert (history.line.plate_appearances, history.line.home_runs, history.line.strikeouts) == (2, 1, 1)
    assert history.pitches_seen == 5 and history.pitch_counts == {"SI": 3, "CH": 2}
    assert [(pa.pitches, pa.result) for pa in history.plate_appearances] == [(3, "strikeout"), (2, "home_run")]
    assert history.small_sample


@needs_cache
def test_never_faced_each_other():
    history = get_matchup_history(1, 2)
    assert history.line.plate_appearances == 0 and history.plate_appearances == []
    assert history.seasons == [] and history.small_sample and history.line.avg is None


# Official 2026 head-to-head lines from the MLB Stats API (stats=vsPlayer).
@needs_cache
@pytest.mark.parametrize("pitcher_id, batter_id, expected", [
    (693645, 660821, (14, 11, 3, 0, 3, 4, 0, 0.273, 0.429, 0.273)),   # Schlittler vs. J. Sánchez
    (593958, 660271, (13, 11, 3, 1, 2, 3, 0, 0.273, 0.385, 0.636)),   # E. Rodriguez vs. Ohtani
])
def test_matches_official_head_to_head(pitcher_id, batter_id, expected):
    history = get_matchup_history(pitcher_id, batter_id)
    line = history.line
    assert (line.plate_appearances, line.at_bats, line.hits, line.home_runs, line.walks,
            line.strikeouts, line.hit_by_pitch, line.avg, line.obp, line.slg) == expected
    assert history.seasons == [2026]          # official career totals are larger: 17 and 36 PA
    assert len(history.plate_appearances) == expected[0]
    assert not history.small_sample
