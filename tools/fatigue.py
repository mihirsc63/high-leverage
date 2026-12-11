"""Reliever availability: rest days, recent pitch counts, and a fatigue flag."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from data.queries import get_pitcher_workload

LOOKBACK_DAYS = 14

# Calibrated on 2026 relief usage: managers used a reliever in each "unavailable" spot
# in under 0.5% of relief appearances (see tests/test_fatigue.py).
UNAVAILABLE_STREAK_DAYS = 2      # pitched each of the last 2 days -> today would be a 3rd straight
UNAVAILABLE_YESTERDAY_PITCHES = 30
UNAVAILABLE_LAST_3_PITCHES = 50
START_PITCHES = 60               # an outing this long is a start, which needs days to recover
START_RECOVERY_DAYS = 4
TIRED_LAST_3_PITCHES = 40

Status = Literal["fresh", "tired", "unavailable"]


class Availability(BaseModel):
    pitcher_id: int
    game_date: date
    last_appearance: date | None
    days_rest: int | None
    consecutive_days: int
    pitches_yesterday: int
    pitches_last_3_days: int
    pitches_last_7_days: int
    appearances_last_7_days: int
    status: Status
    reasons: list[str]


def compute_availability(workload: pd.DataFrame, pitcher_id: int, game_date: date) -> Availability:
    """Fatigue for one pitcher on one date, from one row per game with `game_date` and `pitches`."""
    games = workload.assign(day=pd.to_datetime(workload["game_date"]).dt.date)
    games = games[games["day"] < game_date]                 # never look at today or later
    per_day = games.groupby("day")["pitches"].sum()         # doubleheaders count as one day
    pitched = {day: int(count) for day, count in per_day.items()}

    def pitches_on(days_ago: int) -> int:
        return pitched.get(game_date - timedelta(days=days_ago), 0)

    def pitches_within(days: int) -> int:
        return sum(pitches_on(days_ago) for days_ago in range(1, days + 1))

    streak = 0
    while pitches_on(streak + 1) > 0:
        streak += 1

    last = max(pitched) if pitched else None
    yesterday, last_3 = pitches_on(1), pitches_within(3)
    week_ago = game_date - timedelta(days=7)
    recent_start = games[(games["pitches"] >= START_PITCHES)
                         & (games["day"] >= game_date - timedelta(days=START_RECOVERY_DAYS))]

    unavailable = []
    if streak >= UNAVAILABLE_STREAK_DAYS:
        unavailable.append(f"pitched each of the last {streak} days")
    if yesterday >= UNAVAILABLE_YESTERDAY_PITCHES:
        unavailable.append(f"threw {yesterday} pitches yesterday")
    if last_3 >= UNAVAILABLE_LAST_3_PITCHES:
        unavailable.append(f"threw {last_3} pitches in the last 3 days")
    if not recent_start.empty:
        start = recent_start.iloc[-1]
        unavailable.append(f"threw {int(start['pitches'])} pitches on {start['day']}")

    tired = []
    if yesterday > 0:
        tired.append(f"pitched yesterday ({yesterday} pitches)")
    if last_3 >= TIRED_LAST_3_PITCHES:
        tired.append(f"threw {last_3} pitches in the last 3 days")

    status: Status = "unavailable" if unavailable else "tired" if tired else "fresh"
    return Availability(
        pitcher_id=pitcher_id,
        game_date=game_date,
        last_appearance=last,
        days_rest=(game_date - last).days - 1 if last else None,
        consecutive_days=streak,
        pitches_yesterday=yesterday,
        pitches_last_3_days=last_3,
        pitches_last_7_days=pitches_within(7),
        appearances_last_7_days=int((games["day"] >= week_ago).sum()),
        status=status,
        reasons=unavailable or tired,
    )


def get_reliever_availability(pitcher_id: int, game_date: date) -> Availability:
    """Availability for one pitcher before a game on `game_date`. This is what agents call."""
    workload = get_pitcher_workload(pitcher_id, before=game_date, days=LOOKBACK_DAYS)
    return compute_availability(workload, pitcher_id, game_date)


def get_bullpen_availability(pitcher_ids: list[int], game_date: date) -> list[Availability]:
    """Availability for a whole bullpen, in the order given."""
    return [get_reliever_availability(pitcher_id, game_date) for pitcher_id in pitcher_ids]
