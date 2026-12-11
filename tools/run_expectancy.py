"""Run expectancy: how many runs a team should score from here to the end of the inning."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from pydantic import BaseModel

from data.queries import get_plate_appearance_states

DEFAULT_SEASON = 2026
MAX_RUNS = 10
INNING_OVER = -1


def base_state(on_first: bool, on_second: bool, on_third: bool) -> int:
    """Encode the runners as one number: 0 = empty ... 7 = loaded."""
    return int(on_first) + 2 * int(on_second) + 4 * int(on_third)


def base_out_state(outs: int, bases: int) -> int:
    """Combine outs (0-2) and bases (0-7) into one of 24 states, numbered 0-23."""
    return outs * 8 + bases


@dataclass
class RunTables:
    """Everything learned from one season, keyed by base-out state (0-23)."""
    expected_runs: dict[int, float]
    run_distribution: dict[int, list[float]]
    transitions: dict[int, list[tuple[float, int, int]]]
    sample_size: dict[int, int]


def build_run_tables(pas: pd.DataFrame) -> RunTables:
    """Learn the four tables from one row per plate appearance."""
    pas = pas.sort_values(["game_pk", "at_bat_number"])
    walk_off_possible = (pas["inning"] >= 9) & (pas["inning_topbot"] == "Bot")
    pas = pas[~walk_off_possible].copy()

    pas["state"] = (pas["outs"] * 8 + pas["on_first"].astype(int)
                    + 2 * pas["on_second"].astype(int) + 4 * pas["on_third"].astype(int))
    pas["runs_rest"] = pas["inning_end_score"] - pas["bat_score"]

    half_inning = pas.groupby(["game_pk", "inning", "inning_topbot"])
    next_state = half_inning["state"].shift(-1)
    next_score = half_inning["bat_score"].shift(-1)
    pas["next_state"] = next_state.fillna(INNING_OVER).astype(int)
    pas["runs"] = (next_score.fillna(pas["inning_end_score"]) - pas["bat_score"]).astype(int)

    expected = pas.groupby("state")["runs_rest"].mean()
    capped = pas["runs_rest"].clip(upper=MAX_RUNS).astype(int)
    distribution = (pd.crosstab(pas["state"], capped, normalize="index")
                    .reindex(columns=range(MAX_RUNS + 1), fill_value=0.0))

    transitions: dict[int, list[tuple[float, int, int]]] = {}
    sample_size = pas["state"].value_counts()
    for (state, nxt, runs), count in pas.groupby(["state", "next_state", "runs"]).size().items():
        transitions.setdefault(int(state), []).append(
            (float(count / sample_size[state]), int(nxt), int(runs)))

    return RunTables(
        expected_runs={int(s): float(v) for s, v in expected.items()},
        run_distribution={int(s): [float(p) for p in row] for s, row in distribution.iterrows()},
        transitions=transitions,
        sample_size={int(s): int(n) for s, n in sample_size.items()},
    )


@lru_cache(maxsize=4)
def load_run_tables(season: int = DEFAULT_SEASON) -> RunTables:
    """Build the tables once per season, then reuse them. Uses the full season (league environment)."""
    return build_run_tables(get_plate_appearance_states(season))


class RunExpectancy(BaseModel):
    season: int
    outs: int
    on_first: bool
    on_second: bool
    on_third: bool
    expected_runs: float
    sample_size: int


def get_run_expectancy(outs: int, on_first: bool = False, on_second: bool = False,
                       on_third: bool = False, season: int = DEFAULT_SEASON) -> RunExpectancy:
    """Expected runs from this base-out state to the end of the inning. This is what agents call."""
    if outs not in (0, 1, 2):
        raise ValueError("outs must be 0, 1, or 2")
    tables = load_run_tables(season)
    state = base_out_state(outs, base_state(on_first, on_second, on_third))
    return RunExpectancy(season=season, outs=outs, on_first=on_first, on_second=on_second,
                         on_third=on_third, expected_runs=round(tables.expected_runs[state], 3),
                         sample_size=tables.sample_size[state])
