"""Platoon splits: how a pitcher or batter performs against left- and right-handed opponents."""
from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from data.queries import get_batter_pitches, get_pitcher_pitches

Hand = Literal["L", "R"]
Role = Literal["pitcher", "batter"]

HITS = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
WALKS = {"walk", "intent_walk"}
STRIKEOUTS = {"strikeout", "strikeout_double_play"}
SAC_FLIES = {"sac_fly", "sac_fly_double_play"}
SAC_BUNTS = {"sac_bunt", "sac_bunt_double_play"}
NOT_AT_BATS = WALKS | SAC_FLIES | SAC_BUNTS | {"hit_by_pitch", "catcher_interf"}
NOT_PLATE_APPEARANCES = {"truncated_pa"}


class StatLine(BaseModel):
    plate_appearances: int
    at_bats: int
    hits: int
    home_runs: int
    walks: int
    strikeouts: int
    hit_by_pitch: int
    avg: float | None
    obp: float | None
    slg: float | None
    woba: float | None
    k_pct: float | None
    bb_pct: float | None


class SplitLine(StatLine):
    vs_hand: Hand


class PlatoonSplits(BaseModel):
    player_id: int
    role: Role
    season: int | None
    vs_left: SplitLine
    vs_right: SplitLine


def _rate(numerator: float, denominator: float, digits: int = 3) -> float | None:
    """Divide safely: None instead of a crash when the denominator is zero."""
    return round(numerator / denominator, digits) if denominator else None


def compute_stat_line(pitches: pd.DataFrame) -> StatLine:
    """A batting line from any set of pitches: one split, one matchup, one season."""
    ended = pitches[pitches["events"].notna() & ~pitches["events"].isin(NOT_PLATE_APPEARANCES)]
    events = ended["events"]

    plate_appearances = len(ended)
    at_bats = plate_appearances - int(events.isin(NOT_AT_BATS).sum())
    hits = int(events.isin(HITS.keys()).sum())
    total_bases = sum(HITS.get(event, 0) for event in events)
    walks = int(events.isin(WALKS).sum())
    hit_by_pitch = int((events == "hit_by_pitch").sum())
    sac_flies = int(events.isin(SAC_FLIES).sum())
    strikeouts = int(events.isin(STRIKEOUTS).sum())

    return StatLine(
        plate_appearances=plate_appearances,
        at_bats=at_bats,
        hits=hits,
        home_runs=int((events == "home_run").sum()),
        walks=walks,
        strikeouts=strikeouts,
        hit_by_pitch=hit_by_pitch,
        avg=_rate(hits, at_bats),
        obp=_rate(hits + walks + hit_by_pitch, at_bats + walks + hit_by_pitch + sac_flies),
        slg=_rate(total_bases, at_bats),
        woba=_rate(ended["woba_value"].sum(), ended["woba_denom"].sum()),
        k_pct=_rate(100 * strikeouts, plate_appearances, 1),
        bb_pct=_rate(100 * walks, plate_appearances, 1),
    )


def compute_split_line(pitches: pd.DataFrame, opponent_column: str, hand: Hand) -> SplitLine:
    """One stat line against one hand."""
    vs_hand = pitches[pitches[opponent_column] == hand]
    return SplitLine(vs_hand=hand, **compute_stat_line(vs_hand).model_dump())


def compute_platoon_splits(pitches: pd.DataFrame, player_id: int, role: Role,
                           season: int | None = None) -> PlatoonSplits:
    """Both hands at once. Pitchers split by batter stance; batters by pitcher arm."""
    opponent_column = "stand" if role == "pitcher" else "p_throws"
    return PlatoonSplits(
        player_id=player_id,
        role=role,
        season=season,
        vs_left=compute_split_line(pitches, opponent_column, "L"),
        vs_right=compute_split_line(pitches, opponent_column, "R"),
    )


def get_platoon_splits(player_id: int, season: int, role: Role, *,
                       before: date | None = None) -> PlatoonSplits:
    """Platoon splits for one player from the cache. This is what agents call."""
    getter = get_pitcher_pitches if role == "pitcher" else get_batter_pitches
    pitches = getter(player_id, season, before=before)
    return compute_platoon_splits(pitches, player_id, role, season)
