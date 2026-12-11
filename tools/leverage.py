"""Win probability and leverage index: how much the next plate appearance can swing the game."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from data.queries import get_plate_appearance_states
from tools.run_expectancy import (DEFAULT_SEASON, INNING_OVER, RunTables, base_out_state, base_state,
                                  load_run_tables)

MAX_LEAD = 20
EXTRA_INNINGS = 10
GHOST_RUNNER_START = base_out_state(0, base_state(False, True, False))
LOW_LEVERAGE = 0.85
HIGH_LEVERAGE = 2.0


class GameState(BaseModel):
    inning: int = Field(ge=1)
    half: Literal["top", "bottom"]
    outs: int = Field(ge=0, le=2)
    on_first: bool = False
    on_second: bool = False
    on_third: bool = False
    home_score: int = Field(ge=0)
    away_score: int = Field(ge=0)


class LeverageReport(BaseModel):
    state: GameState
    home_win_prob: float
    batting_team_win_prob: float
    leverage_index: float
    category: Literal["low", "medium", "high"]


def _clamp(lead: int) -> int:
    return max(-MAX_LEAD, min(MAX_LEAD, lead))


class WinModel:
    """Exact win probability by walking through the rest of the game with the run tables."""

    def __init__(self, tables: RunTables):
        self.tables = tables
        ghost = tables.run_distribution[GHOST_RUNNER_START]
        home_outscores_away = sum(p_away * sum(ghost[away + 1:]) for away, p_away in enumerate(ghost))
        both_score_the_same = sum(p * p for p in ghost)
        self.extra_inning_tie = home_outscores_away / (1 - both_score_the_same)
        self.average_swing = 1.0

    def home_win_prob(self, inning: int, bottom: bool, state: int, lead: int) -> float:
        """Home team's chance to win, mid-half-inning, with `lead` = home score minus away score."""
        if bottom and inning >= 9 and lead > 0:
            return 1.0
        return self._during_half(min(inning, EXTRA_INNINGS), bottom, state, _clamp(lead))

    @lru_cache(maxsize=None)
    def _during_half(self, inning: int, bottom: bool, state: int, lead: int) -> float:
        total = 0.0
        for runs, probability in enumerate(self.tables.run_distribution[state]):
            if probability:
                new_lead = lead + runs if bottom else lead - runs
                total += probability * self._half_over(inning, bottom, new_lead)
        return total

    def _half_over(self, inning: int, bottom: bool, lead: int) -> float:
        lead = _clamp(lead)
        if not bottom:
            if inning >= 9 and lead > 0:
                return 1.0
            return self._half_starts(inning, True, lead)
        if inning >= 9:
            if lead != 0:
                return 1.0 if lead > 0 else 0.0
            return self._half_starts(inning + 1, False, 0)
        return self._half_starts(inning + 1, False, lead)

    def _half_starts(self, inning: int, bottom: bool, lead: int) -> float:
        if inning >= EXTRA_INNINGS:
            if not bottom and lead == 0:
                return self.extra_inning_tie
            return self._during_half(EXTRA_INNINGS, bottom, GHOST_RUNNER_START, lead)
        return self._during_half(inning, bottom, 0, lead)

    @lru_cache(maxsize=None)
    def expected_swing(self, inning: int, bottom: bool, state: int, lead: int) -> float:
        """Average absolute change in home win probability caused by the next plate appearance."""
        lead = _clamp(lead)
        now = self.home_win_prob(inning, bottom, state, lead)
        total = 0.0
        for probability, next_state, runs in self.tables.transitions[state]:
            new_lead = lead + runs if bottom else lead - runs
            if next_state == INNING_OVER:
                after = self._half_over(min(inning, EXTRA_INNINGS), bottom, new_lead)
            else:
                after = self.home_win_prob(inning, bottom, next_state, new_lead)
            total += probability * abs(after - now)
        return total

    def leverage_index(self, inning: int, bottom: bool, state: int, lead: int) -> float:
        return self.expected_swing(inning, bottom, state, lead) / self.average_swing


@lru_cache(maxsize=4)
def load_win_model(season: int = DEFAULT_SEASON) -> WinModel:
    """Build the model and measure the season's average swing, so that an average PA has LI 1.0."""
    model = WinModel(load_run_tables(season))
    pas = get_plate_appearance_states(season)
    keys = pas.assign(
        bottom=pas["inning_topbot"] == "Bot",
        state=(pas["outs"] * 8 + pas["on_first"].astype(int)
               + 2 * pas["on_second"].astype(int) + 4 * pas["on_third"].astype(int)),
        lead=pas["home_score"] - pas["away_score"],
    ).groupby(["inning", "bottom", "state", "lead"]).size()
    total_swing = sum(model.expected_swing(int(i), bool(b), int(s), int(l)) * n
                      for (i, b, s, l), n in keys.items())
    model.average_swing = total_swing / keys.sum()
    return model


def get_leverage(state: GameState, season: int = DEFAULT_SEASON) -> LeverageReport:
    """Win probability and leverage for one game state. This is what agents call."""
    model = load_win_model(season)
    bottom = state.half == "bottom"
    bases = base_out_state(state.outs, base_state(state.on_first, state.on_second, state.on_third))
    lead = state.home_score - state.away_score
    home = model.home_win_prob(state.inning, bottom, bases, lead)
    li = model.leverage_index(state.inning, bottom, bases, lead)
    category = "low" if li < LOW_LEVERAGE else "high" if li > HIGH_LEVERAGE else "medium"
    return LeverageReport(state=state, home_win_prob=round(home, 3),
                          batting_team_win_prob=round(home if bottom else 1 - home, 3),
                          leverage_index=round(li, 2), category=category)
