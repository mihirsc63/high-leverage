"""Matchup history: everything one batter has done against one pitcher in the cached seasons."""
from __future__ import annotations

from datetime import date

import pandas as pd
from pydantic import BaseModel

from data.queries import get_matchup_pitches
from tools.splits import NOT_PLATE_APPEARANCES, StatLine, compute_stat_line

SMALL_SAMPLE_PA = 10


class MatchupPA(BaseModel):
    game_date: date
    game_pk: int
    inning: int
    pitches: int
    result: str


class MatchupHistory(BaseModel):
    pitcher_id: int
    batter_id: int
    seasons: list[int]
    line: StatLine
    pitches_seen: int
    pitch_counts: dict[str, int]
    small_sample: bool
    plate_appearances: list[MatchupPA]


def compute_matchup(pitches: pd.DataFrame, pitcher_id: int, batter_id: int) -> MatchupHistory:
    """Summarize every pitch between one pitcher and one batter."""
    ended = pitches[pitches["events"].notna() & ~pitches["events"].isin(NOT_PLATE_APPEARANCES)]
    pitches_per_pa = pitches.groupby(["game_pk", "at_bat_number"]).size()
    log = [
        MatchupPA(
            game_date=pd.Timestamp(row.game_date).date(),
            game_pk=int(row.game_pk),
            inning=int(row.inning),
            pitches=int(pitches_per_pa[(row.game_pk, row.at_bat_number)]),
            result=str(row.events),
        )
        for row in ended.itertuples(index=False)
    ]
    line = compute_stat_line(pitches)
    return MatchupHistory(
        pitcher_id=pitcher_id,
        batter_id=batter_id,
        seasons=sorted(int(year) for year in pitches["game_year"].unique()),
        line=line,
        pitches_seen=len(pitches),
        pitch_counts={str(k): int(v) for k, v in pitches["pitch_type"].value_counts().items()},
        small_sample=line.plate_appearances < SMALL_SAMPLE_PA,
        plate_appearances=log,
    )


def get_matchup_history(pitcher_id: int, batter_id: int, *,
                        before: date | None = None) -> MatchupHistory:
    """Matchup history from the cache. This is what agents call."""
    return compute_matchup(get_matchup_pitches(pitcher_id, batter_id, before=before),
                           pitcher_id, batter_id)
