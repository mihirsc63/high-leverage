import pandas as pd
import pytest

from data.queries import STATCAST_GLOB
from tools.run_expectancy import (base_out_state, base_state, build_run_tables, get_run_expectancy)

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")


def test_state_encoding():
    assert base_state(False, False, False) == 0
    assert base_state(True, False, True) == 5
    assert base_state(True, True, True) == 7
    assert base_out_state(1, 5) == 13 and base_out_state(2, 7) == 23


def test_tables_on_two_hand_made_innings():
    # Inning A: leadoff single, then a 2-run homer; that half-inning ends with 2 runs.
    # Inning B: leadoff strikeout, then one more PA; that half-inning ends with 0 runs.
    # (Real innings have more PAs. These are trimmed so you can check every number by hand.)
    pas = pd.DataFrame({
        "game_pk": [1, 1, 1, 1],
        "inning": [1, 1, 2, 2],
        "inning_topbot": ["Top"] * 4,
        "at_bat_number": [1, 2, 3, 4],
        "outs": [0, 0, 0, 1],
        "on_first": [False, True, False, False],
        "on_second": [False] * 4,
        "on_third": [False] * 4,
        "bat_score": [0, 0, 2, 2],
        "inning_end_score": [2, 2, 2, 2],
    })
    tables = build_run_tables(pas)
    empty_no_outs = base_out_state(0, 0)
    assert tables.expected_runs[empty_no_outs] == 1.0          # one inning scored 2, one scored 0
    assert tables.run_distribution[empty_no_outs][:3] == [0.5, 0.0, 0.5]
    assert tables.sample_size[empty_no_outs] == 2
    # From "empty, 0 outs": half the time a single (runner on 1st), half a strikeout (1 out).
    assert tables.transitions[empty_no_outs] == [(0.5, base_out_state(0, 1), 0),
                                                 (0.5, base_out_state(1, 0), 0)]
    assert tables.transitions[base_out_state(0, 1)] == [(1.0, -1, 2)]   # the homer: 2 runs, then the data ends


def test_rejects_impossible_outs():
    with pytest.raises(ValueError):
        get_run_expectancy(3)


@needs_cache
def test_2026_table_values_and_shape():
    assert get_run_expectancy(0).expected_runs == 0.5
    assert get_run_expectancy(0, True, True, True).expected_runs == 2.499
    assert get_run_expectancy(2).expected_runs == 0.105
    for bases in [(False, False, False), (True, False, False), (True, True, True)]:
        values = [get_run_expectancy(outs, *bases).expected_runs for outs in (0, 1, 2)]
        assert values[0] > values[1] > values[2]                # more outs, fewer runs
    assert min(get_run_expectancy(o, a, b, c).sample_size
               for o in (0, 1, 2) for a in (0, 1) for b in (0, 1) for c in (0, 1)) >= 200
