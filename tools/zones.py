"""Zone tendencies: where a pitcher throws, or where a batter is pitched, and what happens there."""
from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from data.queries import get_batter_pitches, get_pitcher_pitches

Role = Literal["pitcher", "batter"]

STRIKE_ZONE = set(range(1, 10))
SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
          "foul_bunt", "bunt_foul_tip", "missed_bunt", "swinging_pitchout"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "foul_tip", "bunt_foul_tip", "missed_bunt",
          "swinging_pitchout"}
NOT_PLATE_APPEARANCES = {"truncated_pa"}


class ZoneCell(BaseModel):
    zone: int
    pitches: int
    pct_of_pitches: float
    swing_pct: float | None
    whiff_pct: float | None
    woba: float | None


class ZoneProfile(BaseModel):
    pitch_type: str
    pitches: int
    zone_pct: float | None
    swing_pct: float | None
    whiff_pct: float | None
    chase_pct: float | None
    zones: list[ZoneCell]


class ZoneTendencies(BaseModel):
    player_id: int
    role: Role
    season: int | None
    overall: ZoneProfile
    by_pitch_type: list[ZoneProfile]


def _pct(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 1) if whole else None


def _woba(pitches: pd.DataFrame) -> float | None:
    ended = pitches[pitches["events"].notna() & ~pitches["events"].isin(NOT_PLATE_APPEARANCES)]
    denom = ended["woba_denom"].sum()
    return round(ended["woba_value"].sum() / denom, 3) if denom else None


def compute_zone_profile(pitches: pd.DataFrame, pitch_type: str) -> ZoneProfile:
    """One pitch type's map: share, swings, whiffs, and damage in every zone."""
    swung = pitches["description"].isin(SWINGS)
    whiffed = pitches["description"].isin(WHIFFS)
    in_zone = pitches["zone"].isin(STRIKE_ZONE)
    total = len(pitches)

    cells = []
    for zone, group in pitches.groupby("zone"):
        zone_swings = int(group["description"].isin(SWINGS).sum())
        cells.append(ZoneCell(
            zone=int(zone),
            pitches=len(group),
            pct_of_pitches=round(100 * len(group) / total, 1),
            swing_pct=_pct(zone_swings, len(group)),
            whiff_pct=_pct(int(group["description"].isin(WHIFFS).sum()), zone_swings),
            woba=_woba(group),
        ))

    return ZoneProfile(
        pitch_type=pitch_type,
        pitches=total,
        zone_pct=_pct(int(in_zone.sum()), total),
        swing_pct=_pct(int(swung.sum()), total),
        whiff_pct=_pct(int(whiffed.sum()), int(swung.sum())),
        chase_pct=_pct(int((swung & ~in_zone).sum()), int((~in_zone).sum())),
        zones=cells,
    )


def compute_zone_tendencies(pitches: pd.DataFrame, player_id: int, role: Role,
                            season: int | None = None) -> ZoneTendencies:
    """The overall map plus one map per pitch type, most-used first."""
    located = pitches.dropna(subset=["zone", "pitch_type"])
    by_type = [compute_zone_profile(group, str(pitch_type))
               for pitch_type, group in located.groupby("pitch_type")]
    by_type.sort(key=lambda profile: profile.pitches, reverse=True)
    return ZoneTendencies(player_id=player_id, role=role, season=season,
                          overall=compute_zone_profile(located, "ALL"), by_pitch_type=by_type)


def get_zone_tendencies(player_id: int, season: int, role: Role, *,
                        before: date | None = None) -> ZoneTendencies:
    """Zone tendencies for one player from the cache. This is what agents call."""
    getter = get_pitcher_pitches if role == "pitcher" else get_batter_pitches
    return compute_zone_tendencies(getter(player_id, season, before=before), player_id, role, season)
