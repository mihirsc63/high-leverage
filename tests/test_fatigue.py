from datetime import date

import pandas as pd
import pytest

from data.queries import STATCAST_GLOB, get_appearances
from tools.fatigue import compute_availability, get_reliever_availability

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")
GAME_DAY = date(2026, 7, 10)
FLUHARTY = 689254


def _workload(*games):
    """Build a workload table from (date, pitches) pairs."""
    return pd.DataFrame(games, columns=["game_date", "pitches"])


def _status(*games):
    return compute_availability(_workload(*games), pitcher_id=1, game_date=GAME_DAY)


def test_rested_reliever_is_fresh():
    result = _status((date(2026, 7, 7), 15))
    assert (result.status, result.days_rest, result.consecutive_days, result.reasons) == ("fresh", 2, 0, [])


def test_pitched_yesterday_is_tired():
    result = _status((date(2026, 7, 9), 12))
    assert result.status == "tired" and result.days_rest == 0
    assert result.reasons == ["pitched yesterday (12 pitches)"]


@pytest.mark.parametrize("games, reason", [
    ([(date(2026, 7, 9), 10), (date(2026, 7, 8), 10)], "pitched each of the last 2 days"),
    ([(date(2026, 7, 9), 31)], "threw 31 pitches yesterday"),
    ([(date(2026, 7, 7), 28), (date(2026, 7, 8), 0), (date(2026, 7, 9), 22)],
     "threw 50 pitches in the last 3 days"),
    ([(date(2026, 7, 6), 95)], "threw 95 pitches on 2026-07-06"),
])
def test_unavailable_rules(games, reason):
    result = _status(*games)
    assert result.status == "unavailable" and reason in result.reasons


def test_starter_recovers_after_four_days():
    assert _status((date(2026, 7, 5), 95)).status == "fresh"     # 5 days ago


def test_doubleheader_counts_as_one_day_and_today_is_ignored():
    result = _status((date(2026, 7, 9), 12), (date(2026, 7, 9), 10), (GAME_DAY, 40))
    assert result.pitches_yesterday == 22 and result.consecutive_days == 1
    assert "threw 40" not in " ".join(result.reasons)


def test_no_recent_appearances():
    result = _status()
    assert (result.status, result.last_appearance, result.days_rest) == ("fresh", None, None)


# Statcast's pitcher_days_since_prev_game for these outings: 6/24 -> 1, 6/27 -> 3, 6/29 -> 2, 6/30 -> 1.
@needs_cache
def test_fluharty_real_workload():
    result = get_reliever_availability(FLUHARTY, date(2026, 7, 1))
    assert result.last_appearance == date(2026, 6, 30) and result.days_rest == 0
    assert (result.consecutive_days, result.pitches_yesterday, result.pitches_last_3_days) == (2, 14, 16)
    assert (result.pitches_last_7_days, result.appearances_last_7_days) == (50, 4)
    assert result.status == "unavailable"


@needs_cache
def test_thresholds_match_how_managers_used_relievers():
    """Managers should almost never have used a reliever this tool calls unavailable."""
    appearances = get_appearances(2026)
    by_pitcher = {pitcher: games for pitcher, games in appearances.groupby("pitcher")}
    relief = appearances[~appearances["started"]].sample(3000, random_state=3)
    statuses = [compute_availability(by_pitcher[row.pitcher], row.pitcher,
                                     pd.Timestamp(row.game_date).date()).status
                for row in relief.itertuples(index=False)]
    shares = pd.Series(statuses).value_counts(normalize=True)
    assert shares.get("unavailable", 0) < 0.02
    assert shares.get("fresh", 0) > 0.75
