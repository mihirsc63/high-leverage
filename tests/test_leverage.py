import pytest
from pydantic import ValidationError

from data.queries import STATCAST_GLOB, get_plate_appearance_states
from tools.leverage import GameState, WinModel, get_leverage, load_win_model
from tools.run_expectancy import INNING_OVER, RunTables, base_out_state

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")


def _coin_flip_model():
    """Every half-inning scores 0 or 1 run, 50/50. Small enough to solve by hand."""
    half = [0.5, 0.5] + [0.0] * 9
    tables = RunTables(expected_runs={s: 0.5 for s in range(24)},
                       run_distribution={s: half for s in range(24)},
                       transitions={s: [(1.0, INNING_OVER, 0)] for s in range(24)},
                       sample_size={s: 1 for s in range(24)})
    return WinModel(tables)


def test_win_probability_by_hand():
    model = _coin_flip_model()
    empty = base_out_state(0, 0)
    # Extra innings: home wins if it scores 1 after away scores 0 (0.25), ties replay -> 0.5.
    assert model.extra_inning_tie == pytest.approx(0.5)
    # Bottom 9th, tied: 50% walk-off, 50% extra innings at 0.5 -> 0.75.
    assert model.home_win_prob(9, True, empty, 0) == pytest.approx(0.75)
    # Top 9th, home up 1: away scores 0 (50%, home wins) or 1 (50%, then the 0.75 spot) -> 0.875.
    assert model.home_win_prob(9, False, empty, 1) == pytest.approx(0.875)
    # Bottom 9th with the home team ahead: the game is already over.
    assert model.home_win_prob(9, True, empty, 2) == 1.0


def test_impossible_game_state_is_rejected():
    with pytest.raises(ValidationError):
        GameState(inning=9, half="bottom", outs=3, home_score=0, away_score=0)


@needs_cache
def test_matches_savant_win_expectancy():
    pas = get_plate_appearance_states(2026).dropna(subset=["home_win_exp"]).sample(5000, random_state=1)
    model = load_win_model(2026)
    errors = [
        abs(model.home_win_prob(int(r.inning), r.inning_topbot == "Bot",
                                int(r.outs) * 8 + int(r.on_first) + 2 * int(r.on_second) + 4 * int(r.on_third),
                                int(r.home_score - r.away_score)) - r.home_win_exp)
        for r in pas.itertuples(index=False)
    ]
    assert sum(errors) / len(errors) < 0.005          # measured: 0.0018 across all 184,288 PAs


@needs_cache
def test_leverage_landmarks():
    first_pitch = get_leverage(GameState(inning=1, half="top", outs=0, home_score=0, away_score=0))
    assert first_pitch.home_win_prob == 0.5
    assert first_pitch.leverage_index == pytest.approx(0.86, abs=0.05)      # Tango: ~0.86
    biggest = get_leverage(GameState(inning=9, half="bottom", outs=2, on_first=True, on_second=True,
                                     on_third=True, home_score=3, away_score=4))
    assert biggest.leverage_index == pytest.approx(10.9, abs=0.5)         # Tango: ~10.9
    assert biggest.category == "high"
    blowout = get_leverage(GameState(inning=5, half="bottom", outs=0, home_score=0, away_score=8))
    assert blowout.leverage_index < 0.3 and blowout.category == "low"


@needs_cache
def test_average_plate_appearance_has_leverage_one():
    model = load_win_model(2026)
    pas = get_plate_appearance_states(2026).sample(5000, random_state=2)
    values = [model.leverage_index(int(r.inning), r.inning_topbot == "Bot",
                                   int(r.outs) * 8 + int(r.on_first) + 2 * int(r.on_second) + 4 * int(r.on_third),
                                   int(r.home_score - r.away_score))
              for r in pas.itertuples(index=False)]
    assert sum(values) / len(values) == pytest.approx(1.0, abs=0.05)
