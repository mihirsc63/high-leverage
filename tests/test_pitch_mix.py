import pandas as pd
import pytest

from data.queries import STATCAST_GLOB
from tools.pitch_mix import compute_pitch_mix, get_pitch_mix

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")
ALCANTARA = 645261


def test_usage_and_velocity_on_hand_made_data():
    pitches = pd.DataFrame({
        "pitch_type": ["FF", "FF", "FF", "SL", None],
        "pitch_name": ["4-Seam Fastball"] * 3 + ["Slider", None],
        "release_speed": [95.0, 96.0, 97.0, 85.0, 90.0],
        "stand": ["R", "R", "L", "L", "R"],
    })
    mix = compute_pitch_mix(pitches, pitcher_id=1)
    assert mix.total_pitches == 4
    fastball, slider = mix.pitches
    assert (fastball.pitch_type, fastball.pitches, fastball.usage_pct) == ("FF", 3, 75.0)
    assert (fastball.avg_velocity, fastball.max_velocity) == (96.0, 97.0)
    assert (slider.pitch_type, slider.usage_pct) == ("SL", 25.0)


def test_batter_side_filter():
    pitches = pd.DataFrame({
        "pitch_type": ["FF", "FF", "SL"],
        "pitch_name": ["4-Seam Fastball", "4-Seam Fastball", "Slider"],
        "release_speed": [95.0, 96.0, 85.0],
        "stand": ["R", "L", "L"],
    })
    vs_left = compute_pitch_mix(pitches, pitcher_id=1, batter_side="L")
    assert vs_left.total_pitches == 2
    assert {p.pitch_type: p.usage_pct for p in vs_left.pitches} == {"FF": 50.0, "SL": 50.0}


def test_empty_split_does_not_crash():
    empty = pd.DataFrame(columns=["pitch_type", "pitch_name", "release_speed", "stand"])
    mix = compute_pitch_mix(empty, pitcher_id=1)
    assert mix.total_pitches == 0 and mix.pitches == []


@needs_cache
def test_alcantara_matches_official_pitch_count():
    mix = get_pitch_mix(ALCANTARA, 2026)
    assert mix.total_pitches == 3293
    assert sum(p.usage_pct for p in mix.pitches) == pytest.approx(100, abs=0.5)
    top = mix.pitches[0]
    assert (top.pitch_type, top.pitches, top.usage_pct, top.avg_velocity) == ("SI", 865, 26.3, 97.3)


@needs_cache
def test_left_and_right_splits_add_up():
    total = get_pitch_mix(ALCANTARA, 2026).total_pitches
    left = get_pitch_mix(ALCANTARA, 2026, "L").total_pitches
    right = get_pitch_mix(ALCANTARA, 2026, "R").total_pitches
    assert left + right == total
