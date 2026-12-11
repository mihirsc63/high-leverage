"""Pitch mix: how often a pitcher throws each pitch, and how hard."""
from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from data.queries import get_pitcher_pitches

Hand = Literal["L", "R"]


class PitchUsage(BaseModel):
    pitch_type: str
    pitch_name: str
    pitches: int
    usage_pct: float
    avg_velocity: float | None
    max_velocity: float | None


class PitchMix(BaseModel):
    pitcher_id: int
    season: int | None
    batter_side: Hand | None
    total_pitches: int
    pitches: list[PitchUsage]


def _round(value: float) -> float | None:
    """Round to one decimal, turning missing values into None."""
    return None if pd.isna(value) else round(float(value), 1)


def compute_pitch_mix(pitches: pd.DataFrame, pitcher_id: int, season: int | None = None,
                      batter_side: Hand | None = None) -> PitchMix:
    """Usage % and velocity by pitch type from a DataFrame of one pitcher's pitches."""
    if batter_side is not None:
        pitches = pitches[pitches["stand"] == batter_side]
    classified = pitches.dropna(subset=["pitch_type"])
    total = len(classified)

    usage = []
    for (pitch_type, pitch_name), group in classified.groupby(["pitch_type", "pitch_name"]):
        usage.append(PitchUsage(
            pitch_type=pitch_type,
            pitch_name=pitch_name,
            pitches=len(group),
            usage_pct=round(100 * len(group) / total, 1),
            avg_velocity=_round(group["release_speed"].mean()),
            max_velocity=_round(group["release_speed"].max()),
        ))
    usage.sort(key=lambda row: row.pitches, reverse=True)
    return PitchMix(pitcher_id=pitcher_id, season=season, batter_side=batter_side,
                    total_pitches=total, pitches=usage)


def get_pitch_mix(pitcher_id: int, season: int, batter_side: Hand | None = None, *,
                  before: date | None = None) -> PitchMix:
    """Pitch mix for one pitcher from the cache. This is what agents call."""
    pitches = get_pitcher_pitches(pitcher_id, season, before=before)
    return compute_pitch_mix(pitches, pitcher_id, season, batter_side)
